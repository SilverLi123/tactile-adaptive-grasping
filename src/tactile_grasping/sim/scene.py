"""Parametric MuJoCo scene builder supporting official XTac-UMI G1 RS00 MJCF and simple fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

ObjectType = Literal["rigid_block", "fragile_egg", "soft_bread"]
GripperModel = Literal["xtac_umi_g1", "simple"]
GripperSide = Literal["left", "right"]

# Simple fallback stroke (meters)
MAX_APERTURE_M: float = 0.085
HALF_STROKE_M: float = MAX_APERTURE_M / 2.0

# Official XTac-UMI G1 RS00 hinge opening limit (rad), from taccap_description model.json
XTAC_RS00_MAX_RAD: float = 0.5047492196767601
XTAC_RS00_EEF_OFFSET_X_M: float = 0.03485
XTAC_RS00_MOUNT_Z_M: float = 0.214
XTAC_RS00_CLOSED_GEL_CENTER_GAP_M: float = 0.0058


@dataclass(frozen=True)
class ObjectSpec:
    """Physical specification for one simulated grasping object."""

    object_type: ObjectType
    geom_type: Literal["box", "ellipsoid"]
    width_m: float                  # Dimension gripped between left and right fingers
    depth_m: float                  # Orthogonal horizontal dimension along finger pad width
    height_m: float                 # Vertical Z dimension resting on table
    mass_kg: float
    friction: float
    solref: tuple[float, float]     # MuJoCo contact stiffness/damping parameters
    damage_force_n: float           # Peak single-finger contact force limit before damage
    max_compression_ratio: float    # Max allowed width compression ratio before crush damage
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class GripperBindings:
    """Compiled MuJoCo IDs and normalization contract for a gripper model."""

    gripper_model: GripperModel
    lift_qpos_adr: int
    left_qpos_adr: int
    right_qpos_adr: int
    left_collision_geom_id: int
    right_collision_geom_id: int
    left_sensor_geom_id: int
    right_sensor_geom_id: int
    obj_body_id: int
    obj_geom_id: int
    lift_act_id: int
    finger_act_ids: tuple[int, ...]
    finger_ctrl_max: float          # Actuator command value corresponding to normalized w = 1.0
    opening_axis: int               # World axis index along which fingers open (0=X, 1=Y)
    closed_sensor_center_gap_m: float
    is_rotary_mimic: bool           # True for official XTac-UMI G1 hinge + mimic joint


def sample_object_spec(
    object_type: ObjectType,
    rng: np.random.Generator | None = None,
    randomize: bool = True,
) -> ObjectSpec:
    """Create a canonical or randomized ``ObjectSpec`` for the requested stiffness class."""
    r = rng if rng is not None else np.random.default_rng(0)

    def _u(lo: float, hi: float, mid: float) -> float:
        return float(r.uniform(lo, hi)) if randomize else float(mid)

    if object_type == "rigid_block":
        return ObjectSpec(
            object_type="rigid_block",
            geom_type="box",
            width_m=_u(0.024, 0.048, 0.036),
            depth_m=_u(0.030, 0.040, 0.036),
            height_m=_u(0.044, 0.052, 0.048),
            mass_kg=_u(0.080, 0.130, 0.100),
            friction=_u(0.65, 0.85, 0.75),
            solref=(0.008, 1.0),
            damage_force_n=12.0,
            max_compression_ratio=0.50,
            rgba=(0.25, 0.50, 0.85, 1.0),
        )

    if object_type == "fragile_egg":
        return ObjectSpec(
            object_type="fragile_egg",
            geom_type="ellipsoid",
            width_m=_u(0.040, 0.054, 0.046),
            depth_m=_u(0.040, 0.050, 0.046),
            height_m=_u(0.054, 0.062, 0.058),
            mass_kg=_u(0.052, 0.068, 0.060),
            friction=_u(0.65, 0.85, 0.75),
            solref=(0.015, 1.0),
            damage_force_n=3.5,
            max_compression_ratio=0.30,
            rgba=(0.95, 0.89, 0.76, 1.0),
        )

    if object_type == "soft_bread":
        return ObjectSpec(
            object_type="soft_bread",
            geom_type="box",
            width_m=_u(0.036, 0.056, 0.046),
            depth_m=_u(0.036, 0.048, 0.042),
            height_m=_u(0.044, 0.052, 0.048),
            mass_kg=_u(0.032, 0.052, 0.042),
            friction=_u(0.75, 0.95, 0.85),
            solref=(0.045, 1.0),
            damage_force_n=2.2,
            max_compression_ratio=0.35,
            rgba=(0.86, 0.65, 0.36, 1.0),
        )

    raise ValueError(
        f"Unsupported object_type '{object_type}'. "
        "Expected 'rigid_block', 'fragile_egg', or 'soft_bread'."
    )


def build_grasp_scene_xml(
    spec: ObjectSpec,
    sim_dt: float = 0.001,
    finger_kp: float = 600.0,
    finger_kv: float = 12.0,
    finger_force_limit: float = 20.0,
    pad_solref: tuple[float, float] = (0.015, 1.0),
) -> str:
    """Generate the lightweight self-contained geometric parallel-jaw MJCF scene (fallback)."""
    hx = spec.width_m / 2.0
    hy = spec.depth_m / 2.0
    hz = spec.height_m / 2.0
    obj_z = hz + 0.0005
    rgba_str = " ".join(f"{c:.3f}" for c in spec.rgba)
    pad_solref_str = f"{pad_solref[0]:.4f} {pad_solref[1]:.3f}"
    obj_solref_str = f"{spec.solref[0]:.4f} {spec.solref[1]:.3f}"
    friction_str = f"{spec.friction:.3f} 0.020 0.002"

    return f"""<mujoco model="tactile_adaptive_grasp_simple_{spec.object_type}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{sim_dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.88 0.90 0.92" rgb2="0.80 0.83 0.86"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
    <material name="metal_mat" rgba="0.28 0.31 0.36 1.0" specular="0.4" shininess="0.4"/>
    <material name="pad_mat" rgba="0.14 0.62 0.56 1.0" specular="0.1" shininess="0.1"/>
    <material name="obj_mat" rgba="{rgba_str}" specular="0.15" shininess="0.2"/>
  </asset>

  <worldbody>
    <light pos="0.2 -0.3 0.6" dir="-0.2 0.3 -0.6" directional="true"/>
    <camera name="front" pos="0.0 -0.26 0.14" xyaxes="1 0 0 0 0.32 0.95"/>
    <camera name="side" pos="0.24 -0.10 0.12" xyaxes="0.38 0.92 0 -0.28 0.12 0.95"/>

    <geom name="table" type="plane" size="0.5 0.5 0.01" material="table_mat"
          contype="1" conaffinity="2" friction="0.6 0.01 0.001"/>

    <body name="gripper_base" pos="0 0 0.11">
      <joint name="lift_joint" type="slide" axis="0 0 1" range="0.0 0.15" damping="8.0"/>
      <inertial pos="0 0 0" mass="0.25" diaginertia="0.0005 0.0005 0.0005"/>
      <geom name="palm" type="box" size="0.055 0.020 0.014" material="metal_mat"
            contype="0" conaffinity="0"/>

      <body name="left_finger" pos="-0.005 0 -0.078">
        <joint name="left_finger_joint" type="slide" axis="-1 0 0"
               range="0.0 {HALF_STROKE_M:.5f}" damping="0.5"/>
        <inertial pos="-0.008 0 0.02" mass="0.05" diaginertia="0.00005 0.00005 0.00005"/>
        <geom name="left_strut" type="box" pos="-0.010 0 0.032" size="0.005 0.012 0.042"
              material="metal_mat" contype="0" conaffinity="0"/>
        <geom name="left_pad" type="box" pos="0 0 0" size="0.005 0.015 0.020"
              material="pad_mat" contype="4" conaffinity="2" condim="4"
              friction="{friction_str}" solref="{pad_solref_str}" solimp="0.9 0.95 0.002"/>
      </body>

      <body name="right_finger" pos="0.005 0 -0.078">
        <joint name="right_finger_joint" type="slide" axis="1 0 0"
               range="0.0 {HALF_STROKE_M:.5f}" damping="0.5"/>
        <inertial pos="0.008 0 0.02" mass="0.05" diaginertia="0.00005 0.00005 0.00005"/>
        <geom name="right_strut" type="box" pos="0.010 0 0.032" size="0.005 0.012 0.042"
              material="metal_mat" contype="0" conaffinity="0"/>
        <geom name="right_pad" type="box" pos="0 0 0" size="0.005 0.015 0.020"
              material="pad_mat" contype="4" conaffinity="2" condim="4"
              friction="{friction_str}" solref="{pad_solref_str}" solimp="0.9 0.95 0.002"/>
      </body>
    </body>

    <body name="target_object" pos="0 0 {obj_z:.5f}">
      <freejoint name="object_freejoint"/>
      <geom name="object_geom" type="{spec.geom_type}"
            size="{hx:.5f} {hy:.5f} {hz:.5f}"
            mass="{spec.mass_kg:.5f}"
            material="obj_mat"
            contype="2" conaffinity="5" condim="4"
            friction="{friction_str}"
            solref="{obj_solref_str}" solimp="0.85 0.95 0.003"/>
    </body>
  </worldbody>

  <actuator>
    <position name="lift_act" joint="lift_joint" kp="500" kv="60"
              ctrlrange="0.0 0.15" forcerange="-30 30"/>
    <position name="left_finger_act" joint="left_finger_joint"
              kp="{finger_kp:.2f}" kv="{finger_kv:.2f}"
              ctrlrange="0.0 {HALF_STROKE_M:.5f}"
              forcerange="-{finger_force_limit:.2f} {finger_force_limit:.2f}"/>
    <position name="right_finger_act" joint="right_finger_joint"
              kp="{finger_kp:.2f}" kv="{finger_kv:.2f}"
              ctrlrange="0.0 {HALF_STROKE_M:.5f}"
              forcerange="-{finger_force_limit:.2f} {finger_force_limit:.2f}"/>
  </actuator>
</mujoco>
"""


def _build_xtac_world_xml(spec: ObjectSpec, sim_dt: float = 0.001) -> str:
    """World container XML onto which the official XTac-UMI G1 RS00 MJCF is attached."""
    # In official RS00 mounted top-down (180 deg around Y), fingers open along world Y
    hx_depth = spec.depth_m / 2.0
    hy_width = spec.width_m / 2.0
    hz = spec.height_m / 2.0
    obj_z = hz + 0.0005
    rgba_str = " ".join(f"{c:.3f}" for c in spec.rgba)
    obj_solref_str = f"{spec.solref[0]:.4f} {spec.solref[1]:.3f}"
    friction_str = f"{spec.friction:.3f} 0.020 0.002"

    return f"""<mujoco model="xtac_umi_g1_grasp_{spec.object_type}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{sim_dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.22 0.22 0.22" specular="0.15 0.15 0.15"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.90 0.95" rgb2="0.70 0.76 0.84" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.72 0.75 0.79" rgb2="0.63 0.67 0.72"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.06"/>
    <material name="obj_mat" rgba="{rgba_str}" specular="0.15" shininess="0.2"/>
  </asset>

  <worldbody>
    <light pos="0.35 -0.35 0.75" dir="-0.35 0.35 -0.75" directional="true" diffuse="0.55 0.55 0.55"/>
    <light pos="-0.25 0.30 0.65" dir="0.25 -0.30 -0.65" directional="true" diffuse="0.25 0.25 0.25"/>
    <camera name="front" pos="0.46 0.0 0.215" xyaxes="0 1 0 -0.18 0 0.984"/>
    <camera name="side" pos="0.34 -0.32 0.22" xyaxes="0.68 0.73 0 -0.18 0.17 0.97"/>

    <geom name="table" type="plane" size="0.5 0.5 0.01" material="table_mat"
          friction="0.6 0.01 0.001"/>

    <!-- Vertical Z lift stage; official RS00 slave attaches top-down at gripper_mount -->
    <body name="lift_stage" pos="{XTAC_RS00_EEF_OFFSET_X_M:.5f} 0.0 {XTAC_RS00_MOUNT_Z_M:.5f}">
      <joint name="lift_joint" type="slide" axis="0 0 1" range="0.0 0.15" damping="20.0"/>
      <inertial pos="0 0 0" mass="0.20" diaginertia="0.001 0.001 0.001"/>
      <frame name="gripper_mount" pos="0 0 0" quat="0 0 1 0"/>
    </body>

    <body name="target_object" pos="0 0 {obj_z:.5f}">
      <freejoint name="object_freejoint"/>
      <geom name="object_geom" type="{spec.geom_type}"
            size="{hx_depth:.5f} {hy_width:.5f} {hz:.5f}"
            mass="{spec.mass_kg:.5f}"
            material="obj_mat"
            condim="4"
            friction="{friction_str}"
            solref="{obj_solref_str}" solimp="0.85 0.95 0.003"/>
    </body>
  </worldbody>

  <actuator>
    <position name="lift_act" joint="lift_joint" kp="2500" kv="200"
              ctrlrange="0.0 0.15" forcerange="-80 80"/>
  </actuator>
</mujoco>
"""


def compile_grasp_model(
    spec: ObjectSpec,
    gripper_model: GripperModel = "xtac_umi_g1",
    side: GripperSide = "right",
    sim_dt: float = 0.001,
    finger_kp: float = 600.0,
    finger_kv: float = 12.0,
    finger_force_limit: float = 20.0,
) -> tuple[mujoco.MjModel, GripperBindings]:
    """Compile a MuJoCo ``MjModel`` and return its ``GripperBindings``."""
    if gripper_model == "simple":
        xml = build_grasp_scene_xml(
            spec,
            sim_dt=sim_dt,
            finger_kp=finger_kp,
            finger_kv=finger_kv,
            finger_force_limit=finger_force_limit,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        bindings = GripperBindings(
            gripper_model="simple",
            lift_qpos_adr=int(
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")]
            ),
            left_qpos_adr=int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_joint")
                ]
            ),
            right_qpos_adr=int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_joint")
                ]
            ),
            left_collision_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
            ),
            right_collision_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
            ),
            left_sensor_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
            ),
            right_sensor_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
            ),
            obj_body_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_object")
            ),
            obj_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
            ),
            lift_act_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lift_act")
            ),
            finger_act_ids=(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_finger_act")),
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_finger_act")),
            ),
            finger_ctrl_max=HALF_STROKE_M,
            opening_axis=0,
            closed_sensor_center_gap_m=0.010,
            is_rotary_mimic=False,
        )
        return model, bindings

    if gripper_model == "xtac_umi_g1":
        try:
            from taccap_description import slave_rs00
        except ImportError as exc:
            raise ImportError(
                "Official XTac-UMI G1 MJCF requires 'xtac-umi-description'. "
                "Install with `uv sync --extra sim` or pass gripper_model='simple'."
            ) from exc

        mjcf_path = slave_rs00.get_mjcf_path(side=side, with_mount=False)
        world_spec = mujoco.MjSpec.from_string(_build_xtac_world_xml(spec, sim_dt=sim_dt))
        gripper_spec = mujoco.MjSpec.from_file(str(mjcf_path))

        # Disable MuJoCo's convex hull over the entire concave finger link (which creates
        # an invisible chord across the finger arch) and enable exact contact directly on
        # the convex tactile silicone gel pad meshes.
        for g in gripper_spec.geoms:
            if g.name in ("left_link_collision", "right_link_collision"):
                g.contype = 0
                g.conaffinity = 0
            elif g.name in ("left_link_visual_gel", "right_link_visual_gel"):
                g.contype = 1
                g.conaffinity = 1
                g.condim = 4
                g.friction = [1.0, 0.02, 0.002]
                g.solref = [0.012, 1.0]

        prefix = "g1/"
        mount_frame = world_spec.frame("gripper_mount")
        world_spec.attach(gripper_spec, prefix=prefix, suffix="", frame=mount_frame)
        model = world_spec.compile()

        left_jnt = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}taccap_left_finger_joint"
        )
        right_jnt = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}taccap_right_finger_joint"
        )
        left_gel_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}left_link_visual_gel")
        )
        right_gel_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}right_link_visual_gel")
        )
        bindings = GripperBindings(
            gripper_model="xtac_umi_g1",
            lift_qpos_adr=int(
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")]
            ),
            left_qpos_adr=int(model.jnt_qposadr[left_jnt]),
            right_qpos_adr=int(model.jnt_qposadr[right_jnt]),
            left_collision_geom_id=left_gel_id,
            right_collision_geom_id=right_gel_id,
            left_sensor_geom_id=left_gel_id,
            right_sensor_geom_id=right_gel_id,
            obj_body_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_object")
            ),
            obj_geom_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
            ),
            lift_act_id=int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lift_act")
            ),
            finger_act_ids=(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}gripper")),
            ),
            finger_ctrl_max=XTAC_RS00_MAX_RAD,
            opening_axis=1,
            closed_sensor_center_gap_m=XTAC_RS00_CLOSED_GEL_CENTER_GAP_M,
            is_rotary_mimic=True,
        )
        return model, bindings

    raise ValueError(
        f"Unsupported gripper_model '{gripper_model}'. Expected 'xtac_umi_g1' or 'simple'."
    )
