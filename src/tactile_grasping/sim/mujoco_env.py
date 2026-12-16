"""MuJoCo multi-stiffness adaptive grasping environment implementing ``GripperBackend``."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

# Prefer headless EGL rendering on Linux/WSL2 unless user explicitly chooses another GL backend
if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

from tactile_grasping.control.interfaces import GripperObservation
from tactile_grasping.sim.scene import (
    GripperBindings,
    GripperModel,
    GripperSide,
    ObjectSpec,
    ObjectType,
    compile_grasp_model,
    sample_object_spec,
)


@dataclass(frozen=True)
class SimConfig:
    """Simulation timing, gripper model choice, sensor noise, and evaluation thresholds."""

    gripper_model: GripperModel = "xtac_umi_g1"
    gripper_side: GripperSide = "right"
    control_hz: float = 30.0
    sim_dt: float = 0.001
    initial_aperture: float = 0.85
    finger_kp: float = 600.0
    finger_kv: float = 12.0
    finger_force_limit: float = 20.0
    force_noise_std: float = 0.015
    pos_noise_std: float = 0.0005
    lift_height_m: float = 0.10
    lift_success_min_gain_m: float = 0.055
    settle_sim_steps: int = 80
    render_width: int = 480
    render_height: int = 360


@dataclass(frozen=True)
class EpisodeOutcome:
    """Quantitative physical outcome of one closed-loop grasp-and-lift trial."""

    policy_name: str
    object_type: ObjectType
    seed: int
    object_width_m: float
    object_mass_kg: float
    damage_force_n: float
    success: bool
    lifted: bool
    damaged: bool
    slipped: bool
    peak_force_n: float
    peak_compression_ratio: float
    initial_object_z_m: float
    final_object_z_m: float
    lift_gain_m: float
    settled_step: int | None
    total_steps: int


class MuJoCoGraspEnv:
    """MuJoCo adaptive grasping environment implementing ``GripperBackend``.

    Uses the official Xense XTac-UMI G1 RS00 MJCF by default (or the lightweight
    ``simple`` parallel-jaw fallback). Exposes normalized aperture ``w in [0.0, 1.0]``
    and bilateral 6D fingertip contact wrenches ``[fx, fy, fz, tx, ty, tz]`` measured
    at the left/right tactile gel pad frames via ``mujoco.mj_contactForce``.
    """

    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        self._substeps = max(1, int(round(1.0 / (self.config.control_hz * self.config.sim_dt))))

        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.spec: ObjectSpec | None = None
        self.bindings: GripperBindings | None = None
        self._renderer: mujoco.Renderer | None = None
        self._scene_option: mujoco.MjvOption | None = None
        self._rng = np.random.default_rng(0)

        self._target_aperture: float = self.config.initial_aperture
        self._lift_target_m: float = 0.0
        self._initial_obj_z: float = 0.0
        self._peak_force_n: float = 0.0
        self._peak_compression_ratio: float = 0.0
        self._ever_contacted: bool = False

    def reset(
        self,
        object_type: ObjectType = "fragile_egg",
        seed: int = 0,
        randomize: bool = True,
        object_spec: ObjectSpec | None = None,
    ) -> GripperObservation:
        """Compile a fresh MuJoCo scene for ``object_type``, settle the object, and open gripper."""
        self.close_renderer()
        self._rng = np.random.default_rng(seed)
        self.spec = object_spec or sample_object_spec(
            object_type=object_type, rng=self._rng, randomize=randomize
        )
        self.model, self.bindings = compile_grasp_model(
            spec=self.spec,
            gripper_model=self.config.gripper_model,
            side=self.config.gripper_side,
            sim_dt=self.config.sim_dt,
            finger_kp=self.config.finger_kp,
            finger_kv=self.config.finger_kv,
            finger_force_limit=self.config.finger_force_limit,
        )
        self.data = mujoco.MjData(self.model)

        # Initialize open gripper & rest lift stage
        init_w = float(np.clip(self.config.initial_aperture, 0.0, 1.0))
        b = self.bindings
        self.data.qpos[b.lift_qpos_adr] = 0.0
        if b.is_rotary_mimic:
            init_rad = init_w * b.finger_ctrl_max
            self.data.qpos[b.right_qpos_adr] = init_rad
            self.data.qpos[b.left_qpos_adr] = -init_rad
        else:
            init_q = init_w * b.finger_ctrl_max
            self.data.qpos[b.left_qpos_adr] = init_q
            self.data.qpos[b.right_qpos_adr] = init_q

        self._target_aperture = init_w
        self._lift_target_m = 0.0
        self._apply_controls()

        # Let object settle cleanly on table before episode begins
        for _ in range(self.config.settle_sim_steps):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._initial_obj_z = self.get_object_z()
        self._peak_force_n = 0.0
        self._peak_compression_ratio = 0.0
        self._ever_contacted = False
        return self.get_observation()

    def _require_ready(self) -> tuple[mujoco.MjModel, mujoco.MjData, ObjectSpec, GripperBindings]:
        if (
            self.model is None
            or self.data is None
            or self.spec is None
            or self.bindings is None
        ):
            raise RuntimeError("MuJoCoGraspEnv must be reset() before stepping or reading state.")
        return self.model, self.data, self.spec, self.bindings

    def _apply_controls(self) -> None:
        _, data, _, b = self._require_ready()
        ctrl_val = float(np.clip(self._target_aperture, 0.0, 1.0)) * b.finger_ctrl_max
        data.ctrl[b.lift_act_id] = float(np.clip(self._lift_target_m, 0.0, 0.15))
        for act_id in b.finger_act_ids:
            data.ctrl[act_id] = ctrl_val

    def get_true_aperture(self) -> float:
        """Return noiseless normalized gripper aperture in ``[0.0, 1.0]``."""
        _, data, _, b = self._require_ready()
        if b.is_rotary_mimic:
            # Right joint opens positively [0, max_rad], left mirrors negatively [-max_rad, 0]
            q_sym = 0.5 * (float(data.qpos[b.right_qpos_adr]) - float(data.qpos[b.left_qpos_adr]))
            return float(np.clip(q_sym / b.finger_ctrl_max, 0.0, 1.0))
        q_sym = 0.5 * (float(data.qpos[b.left_qpos_adr]) + float(data.qpos[b.right_qpos_adr]))
        return float(np.clip(q_sym / b.finger_ctrl_max, 0.0, 1.0))

    def get_fingertip_gap_m(self) -> float:
        """Return current inner physical gap (meters) between the left and right tactile pads."""
        _, data, _, b = self._require_ready()
        p_l = data.geom_xpos[b.left_sensor_geom_id]
        p_r = data.geom_xpos[b.right_sensor_geom_id]
        center_dist = abs(float(p_l[b.opening_axis] - p_r[b.opening_axis]))
        return max(0.0, center_dist - b.closed_sensor_center_gap_m)

    def get_object_z(self) -> float:
        """Return current world Z height (meters) of the target object center of mass."""
        _, data, _, b = self._require_ready()
        return float(data.xpos[b.obj_body_id, 2])

    def _compute_pad_wrenches(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute local 6D resultant wrenches ``[fx, fy, fz, tx, ty, tz]`` at tactile gel pads."""
        model, data, _, b = self._require_ready()
        f_left_w = np.zeros(3, dtype=np.float64)
        tau_left_w = np.zeros(3, dtype=np.float64)
        f_right_w = np.zeros(3, dtype=np.float64)
        tau_right_w = np.zeros(3, dtype=np.float64)

        left_ref_pos = data.geom_xpos[b.left_sensor_geom_id]
        right_ref_pos = data.geom_xpos[b.right_sensor_geom_id]
        wrench_c = np.zeros(6, dtype=np.float64)

        for i in range(int(data.ncon)):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            # Count contacts between each finger's collision geom and the target object
            if b.obj_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == b.obj_geom_id else g1
            if other not in (b.left_collision_geom_id, b.right_collision_geom_id):
                continue

            mujoco.mj_contactForce(model, data, i, wrench_c)
            # con.frame rows are contact axes in world frame; transpose maps contact -> world
            r_c2w = con.frame.reshape(3, 3).T
            f_world = r_c2w @ wrench_c[:3]
            tau_world = r_c2w @ wrench_c[3:]

            if other == b.left_collision_geom_id:
                sign = -1.0 if g1 == b.left_collision_geom_id else 1.0
                f_pad = sign * f_world
                f_left_w += f_pad
                tau_left_w += sign * tau_world + np.cross(con.pos - left_ref_pos, f_pad)
            else:
                sign = -1.0 if g1 == b.right_collision_geom_id else 1.0
                f_pad = sign * f_world
                f_right_w += f_pad
                tau_right_w += sign * tau_world + np.cross(con.pos - right_ref_pos, f_pad)

        r_left = data.geom_xmat[b.left_sensor_geom_id].reshape(3, 3)
        r_right = data.geom_xmat[b.right_sensor_geom_id].reshape(3, 3)

        left_6d = np.concatenate([r_left.T @ f_left_w, r_left.T @ tau_left_w]).astype(np.float32)
        right_6d = np.concatenate([r_right.T @ f_right_w, r_right.T @ tau_right_w]).astype(
            np.float32
        )
        return left_6d, right_6d

    def _update_physics_monitors(self) -> None:
        _, _, spec, _ = self._require_ready()
        f_l, f_r = self._compute_pad_wrenches()
        f_mag = max(float(np.linalg.norm(f_l[:3])), float(np.linalg.norm(f_r[:3])))
        if f_mag > self._peak_force_n:
            self._peak_force_n = f_mag
        if f_mag > 0.05:
            self._ever_contacted = True
            gap_m = self.get_fingertip_gap_m()
            compression = max(0.0, spec.width_m - gap_m) / max(spec.width_m, 1e-6)
            if compression > self._peak_compression_ratio:
                self._peak_compression_ratio = compression

    def get_observation(self) -> GripperObservation:
        """Read normalized aperture and tactile-pad-frame 6D contact forces (with optional noise)."""
        _, data, _, _ = self._require_ready()
        true_w = self.get_true_aperture()
        f_l, f_r = self._compute_pad_wrenches()

        if self.config.pos_noise_std > 0.0:
            w = float(np.clip(true_w + self._rng.normal(0.0, self.config.pos_noise_std), 0.0, 1.0))
        else:
            w = true_w

        if self.config.force_noise_std > 0.0:
            f_l = (f_l + self._rng.normal(0.0, self.config.force_noise_std, size=6)).astype(
                np.float32
            )
            f_r = (f_r + self._rng.normal(0.0, self.config.force_noise_std, size=6)).astype(
                np.float32
            )

        return GripperObservation(
            timestamp=float(data.time),
            gripper_pos=w,
            force_left=f_l,
            force_right=f_r,
            tactile_left=None,
            tactile_right=None,
        )

    def send_target(self, target_pos: float) -> None:
        """Set normalized gripper aperture target in ``[0.0, 1.0]``."""
        self._target_aperture = float(np.clip(target_pos, 0.0, 1.0))
        self._apply_controls()

    def set_lift_target(self, lift_height_m: float) -> None:
        """Set vertical Z lift-stage target in meters (``[0.0, 0.15]``)."""
        self._lift_target_m = float(np.clip(lift_height_m, 0.0, 0.15))
        self._apply_controls()

    def step(self) -> None:
        """Advance MuJoCo physics by one control interval (``1 / control_hz``)."""
        model, data, _, _ = self._require_ready()
        self._apply_controls()
        for _ in range(self._substeps):
            mujoco.mj_step(model, data)
            self._update_physics_monitors()

    def render(self, camera: str = "front") -> np.ndarray:
        """Render an RGB ``uint8`` frame ``(H, W, 3)`` from the specified MuJoCo camera."""
        model, data, _, _ = self._require_ready()
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                model,
                height=self.config.render_height,
                width=self.config.render_width,
            )
            opt = mujoco.MjvOption()
            # Hide debug sites (e.g. official grip_site cylinder) for clean visual output
            opt.sitegroup[:] = 0
            self._scene_option = opt
        self._renderer.update_scene(data, camera=camera, scene_option=self._scene_option)
        return self._renderer.render().copy()

    def evaluate_outcome(
        self,
        policy_name: str,
        seed: int,
        settled_step: int | None,
        total_steps: int,
    ) -> EpisodeOutcome:
        """Evaluate grasp success, damage, and slip using physical monitors and object height."""
        _, _, spec, _ = self._require_ready()
        final_z = self.get_object_z()
        lift_gain = final_z - self._initial_obj_z

        f_l, f_r = self._compute_pad_wrenches()
        still_in_contact = (
            float(np.linalg.norm(f_l[:3])) > 0.05 and float(np.linalg.norm(f_r[:3])) > 0.05
        )
        lifted = lift_gain >= self.config.lift_success_min_gain_m and still_in_contact
        damaged = (
            self._peak_force_n > spec.damage_force_n
            or self._peak_compression_ratio > spec.max_compression_ratio
        )
        slipped = self._ever_contacted and not lifted
        success = lifted and not damaged

        return EpisodeOutcome(
            policy_name=policy_name,
            object_type=spec.object_type,
            seed=seed,
            object_width_m=spec.width_m,
            object_mass_kg=spec.mass_kg,
            damage_force_n=spec.damage_force_n,
            success=success,
            lifted=lifted,
            damaged=damaged,
            slipped=slipped,
            peak_force_n=self._peak_force_n,
            peak_compression_ratio=self._peak_compression_ratio,
            initial_object_z_m=self._initial_obj_z,
            final_object_z_m=final_z,
            lift_gain_m=lift_gain,
            settled_step=settled_step,
            total_steps=total_steps,
        )

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._scene_option = None

    def close(self) -> None:
        """Release MuJoCo renderer resources."""
        self.close_renderer()
