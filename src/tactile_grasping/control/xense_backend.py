"""Official Xense XTac-UMI G1 hardware backend (xense.taccap + xensesdk) implementing GripperBackend."""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from tactile_grasping.control.interfaces import GripperObservation

GripperSide = Literal["left", "right"]
ImageRotateMode = Literal["auto_ccw90", "auto_cw90", "none", "cw90", "ccw90", "180"]


@dataclass(frozen=True)
class XenseHardwareConfig:
    """Configuration for connecting to an XTac-UMI G1 follower gripper and bilateral tactile sensors."""

    side: GripperSide = "right"
    mcu_device: str | None = None          # Auto-discovered via scan_grippers() when None
    left_sensor_id: str | int = 0          # Xense sensor SN (e.g. 'OP000064') or camera index
    right_sensor_id: str | int = 1
    read_tactile_images: bool = True       # Set False for force-only/no_tactile models for faster 30 Hz
    swap_fingers: bool = False             # Quick swap if left/right tactile USB indices are inverted
    bgr_to_rgb: bool = True                # xensesdk Rectify outputs BGR; TacVerse training uses RGB
    image_rotate: ImageRotateMode = "auto_ccw90"
    dry_run: bool = False                  # Never enable motor or send_target when True
    sensor_only: bool = False              # Skip FollowerGripper connection (for tactile-only checks)
    fallback_aperture: float = 0.85        # Used only when sensor_only=True
    open_on_close: bool = False            # Smoothly open gripper ONLY on normal (non-emergency) close
    open_on_close_target: float = 0.85
    max_consecutive_read_errors: int = 3   # <= 100 ms at 30 Hz before hard abort

    def validate(self) -> None:
        if self.side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got '{self.side}'.")
        if self.image_rotate not in ("auto_ccw90", "auto_cw90", "none", "cw90", "ccw90", "180"):
            raise ValueError(f"Unsupported image_rotate '{self.image_rotate}'.")
        if self.max_consecutive_read_errors < 1:
            raise ValueError("max_consecutive_read_errors must be >= 1.")


def preprocess_xense_rectify(
    img: np.ndarray,
    bgr_to_rgb: bool = True,
    image_rotate: ImageRotateMode = "auto_ccw90",
) -> np.ndarray:
    """Convert raw ``xensesdk`` ``Rectify`` frame to TacVerse-aligned landscape RGB ``uint8``.

    ``xensesdk`` typically outputs ``(700, 400, 3)`` portrait BGR frames, whereas TacVerse
    visuotactile training videos are ``(400, 700, 3)`` landscape RGB frames.
    """
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel tactile image (H, W, 3), got {arr.shape}")

    if bgr_to_rgb:
        arr = arr[:, :, ::-1]

    h, w = arr.shape[:2]
    if image_rotate == "auto_ccw90":
        if h > w:
            arr = np.rot90(arr, k=1)
    elif image_rotate == "auto_cw90":
        if h > w:
            arr = np.rot90(arr, k=3)
    elif image_rotate == "ccw90":
        arr = np.rot90(arr, k=1)
    elif image_rotate == "cw90":
        arr = np.rot90(arr, k=3)
    elif image_rotate == "180":
        arr = np.rot90(arr, k=2)

    return np.ascontiguousarray(arr, dtype=np.uint8)


def extract_snapshot_position(snapshot: Any) -> float:
    """Extract normalized aperture in ``[0.0, 1.0]`` from a ``xense.taccap`` snapshot."""
    for attr in ("position", "measured_position", "pos", "gripper_pos"):
        val = getattr(snapshot, attr, None)
        if val is not None:
            pos = float(val)
            if not np.isfinite(pos):
                raise RuntimeError(f"Non-finite gripper position received from snapshot: {pos}")
            if pos < -0.15 or pos > 1.15:
                raise RuntimeError(
                    f"Gripper snapshot position={pos:.4f} is outside normalized [0, 1] range. "
                    "Verify SDK unit convention (normalized [0,1] vs mm/rad) before running."
                )
            return float(np.clip(pos, 0.0, 1.0))
    raise AttributeError(
        "Could not find a position attribute ('position', 'measured_position', 'pos') "
        f"on gripper snapshot of type {type(snapshot).__name__}."
    )


def _import_taccap(taccap_module: Any | None = None) -> Any:
    if taccap_module is not None:
        return taccap_module
    try:
        return importlib.import_module("xense.taccap")
    except ImportError as exc:
        raise ImportError(
            "Official TacCap-Gripper Python SDK ('xense.taccap') is not installed. "
            "Install from https://github.com/XenseRobotics-AI/TacCap-Gripper on the control host."
        ) from exc


def _import_xense_sensor(sensor_cls: Any | None = None) -> Any:
    if sensor_cls is not None:
        return sensor_cls
    try:
        mod = importlib.import_module("xensesdk")
        return mod.Sensor
    except ImportError as exc:
        raise ImportError(
            "Official Xense tactile SDK ('xensesdk') is not installed. "
            "Install with `pip install xensesdk` on the control host."
        ) from exc


def probe_xense_sdk_compatibility(
    *,
    taccap_module: Any | None = None,
    sensor_cls: Any | None = None,
) -> dict[str, Any]:
    """Zero-motion read-only check of installed xense.taccap and xensesdk API symbols."""
    report: dict[str, Any] = {"taccap": {}, "xensesdk": {}, "compatible": True, "missing": []}

    try:
        taccap = _import_taccap(taccap_module)
        report["taccap"]["installed"] = True
        report["taccap"]["version"] = str(getattr(taccap, "__version__", "unknown"))
        for sym in ("scan_grippers", "FollowerGripper", "ImpedanceConfig", "ImpedanceController"):
            present = hasattr(taccap, sym)
            report["taccap"][sym] = present
            if not present:
                report["compatible"] = False
                report["missing"].append(f"xense.taccap.{sym}")
        imp_cfg = getattr(taccap, "ImpedanceConfig", None)
        has_for_spec = imp_cfg is not None and hasattr(imp_cfg, "for_spec")
        report["taccap"]["ImpedanceConfig.for_spec"] = has_for_spec
        if not has_for_spec:
            report["compatible"] = False
            report["missing"].append("xense.taccap.ImpedanceConfig.for_spec")
    except ImportError as exc:
        report["taccap"]["installed"] = False
        report["taccap"]["error"] = str(exc)
        report["compatible"] = False
        report["missing"].append("xense.taccap")

    try:
        s_cls = _import_xense_sensor(sensor_cls)
        report["xensesdk"]["installed"] = True
        report["xensesdk"]["Sensor.create"] = hasattr(s_cls, "create")
        out_type = getattr(s_cls, "OutputType", None)
        has_rectify = out_type is not None and hasattr(out_type, "Rectify")
        has_force = out_type is not None and hasattr(out_type, "ForceResultant")
        report["xensesdk"]["OutputType.Rectify"] = has_rectify
        report["xensesdk"]["OutputType.ForceResultant"] = has_force
        if not (hasattr(s_cls, "create") and has_rectify and has_force):
            report["compatible"] = False
            if not hasattr(s_cls, "create"):
                report["missing"].append("xensesdk.Sensor.create")
            if not has_rectify:
                report["missing"].append("xensesdk.Sensor.OutputType.Rectify")
            if not has_force:
                report["missing"].append("xensesdk.Sensor.OutputType.ForceResultant")
    except ImportError as exc:
        report["xensesdk"]["installed"] = False
        report["xensesdk"]["error"] = str(exc)
        report["compatible"] = False
        report["missing"].append("xensesdk")

    return report


def scan_available_grippers(taccap_module: Any | None = None) -> list[dict[str, str]]:
    """Discover connected XTac-UMI G1 grippers without enabling motors or commanding motion."""
    taccap = _import_taccap(taccap_module)
    discovered: list[dict[str, str]] = []
    for info in taccap.scan_grippers():
        side_val = getattr(info, "side", None)
        role_val = getattr(info, "role", None)
        discovered.append(
            {
                "side": getattr(side_val, "name", str(side_val)),
                "role": getattr(role_val, "name", str(role_val)),
                "firmware_sn": str(getattr(info, "firmware_sn", "")),
                "mcu_device": str(getattr(info, "mcu_device", "")),
            }
        )
    return discovered


class XenseHardwareBackend:
    """Real-hardware ``GripperBackend`` wrapping ``xense.taccap`` and ``xensesdk``.

    Supports:
    - Zero-config follower discovery via ``scan_grippers()`` (or explicit serial path).
    - Motor spec auto-configuration via ``ImpedanceConfig.for_spec(motor.get_spec())``.
    - Thread-safe non-blocking state reads via ``controller.snapshot()``.
    - Synchronized bilateral tactile ``Rectify`` + 6D ``ForceResultant`` reads via ``xensesdk``.
    - Safe ``dry_run=True`` mode that never enables the motor or sends target commands.
    """

    def __init__(
        self,
        config: XenseHardwareConfig | None = None,
        *,
        taccap_module: Any | None = None,
        sensor_cls: Any | None = None,
    ) -> None:
        self.config = config or XenseHardwareConfig()
        self.config.validate()
        self._taccap_override = taccap_module
        self._sensor_cls_override = sensor_cls

        self._taccap: Any | None = None
        self._sensor_cls: Any | None = None
        self._follower: Any | None = None
        self._impedance_ctrl: Any | None = None
        self._sensor_left: Any | None = None
        self._sensor_right: Any | None = None

        self._connected: bool = False
        self._motor_enabled: bool = False
        self._consecutive_errors: int = 0
        self._last_obs: GripperObservation | None = None
        self.last_dry_run_target: float | None = None
        self.resolved_mcu_device: str | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def __enter__(self) -> XenseHardwareBackend:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(emergency=(exc_type is not None))

    def _resolve_follower_device(self, taccap: Any) -> str:
        if self.config.mcu_device:
            return self.config.mcu_device

        target_side = self.config.side.lower()
        candidates = list(taccap.scan_grippers())
        if not candidates:
            raise RuntimeError("No XTac-UMI G1 grippers detected by xense.taccap.scan_grippers().")

        # Strict Follower/Slave match on requested side — NEVER fall back to a Leader device!
        for info in candidates:
            side_name = getattr(getattr(info, "side", None), "name", str(info.side)).lower()
            role_name = getattr(getattr(info, "role", None), "name", str(info.role)).lower()
            is_follower = ("follower" in role_name or "slave" in role_name) and (
                "leader" not in role_name and "master" not in role_name
            )
            if side_name == target_side and is_follower:
                return str(info.mcu_device)

        available = [
            f"{getattr(getattr(i, 'side', None), 'name', i.side)}/"
            f"{getattr(getattr(i, 'role', None), 'name', i.role)}"
            f"(sn={getattr(i, 'firmware_sn', '')})@{i.mcu_device}"
            for i in candidates
        ]
        raise RuntimeError(
            f"No Follower/Slave gripper found on side='{self.config.side}'. "
            f"Refusing to fall back to non-Follower devices. Detected: {available}. "
            "Check physical connections or pass an explicit mcu_device."
        )

    def connect(self) -> None:
        """Open bilateral tactile sensors and (unless ``sensor_only``) the follower gripper."""
        if self._connected:
            return

        try:
            # 1. Open left & right Xense tactile sensors
            self._sensor_cls = _import_xense_sensor(self._sensor_cls_override)
            left_id = (
                self.config.right_sensor_id
                if self.config.swap_fingers
                else self.config.left_sensor_id
            )
            right_id = (
                self.config.left_sensor_id
                if self.config.swap_fingers
                else self.config.right_sensor_id
            )
            self._sensor_left = self._sensor_cls.create(left_id)
            self._sensor_right = self._sensor_cls.create(right_id)

            # 2. Open follower gripper unless running tactile-only diagnostics
            if not self.config.sensor_only:
                self._taccap = _import_taccap(self._taccap_override)
                mcu_device = self._resolve_follower_device(self._taccap)
                self.resolved_mcu_device = mcu_device
                self._follower = self._taccap.FollowerGripper(mcu_device)

                if not self.config.dry_run:
                    self._follower.motor.enable()
                    self._motor_enabled = True
                    spec = self._follower.motor.get_spec()
                    imp_cfg = self._taccap.ImpedanceConfig.for_spec(spec)
                    self._impedance_ctrl = self._taccap.ImpedanceController(self._follower, imp_cfg)

            self._connected = True
            self._consecutive_errors = 0
        except Exception:
            self.close()
            raise

    def _read_single_sensor(self, sensor: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        assert self._sensor_cls is not None
        out_type = self._sensor_cls.OutputType
        if self.config.read_tactile_images:
            raw_img, raw_force = sensor.selectSensorInfo(
                out_type.Rectify,
                out_type.ForceResultant,
            )
            img = (
                preprocess_xense_rectify(
                    raw_img,
                    bgr_to_rgb=self.config.bgr_to_rgb,
                    image_rotate=self.config.image_rotate,
                )
                if raw_img is not None
                else None
            )
        else:
            res = sensor.selectSensorInfo(out_type.ForceResultant)
            raw_force = res[0] if isinstance(res, tuple) else res
            img = None

        if raw_force is None:
            force = None
        else:
            force = np.asarray(raw_force, dtype=np.float32).reshape(6)
            if not np.all(np.isfinite(force)):
                raise ValueError(f"Non-finite 6D ForceResultant received from xensesdk: {force}")
        return img, force

    def _read_gripper_pos(self) -> float:
        if self.config.sensor_only:
            return float(self.config.fallback_aperture)
        if self._impedance_ctrl is not None:
            return extract_snapshot_position(self._impedance_ctrl.snapshot())
        if self._follower is not None:
            if hasattr(self._follower, "snapshot"):
                return extract_snapshot_position(self._follower.snapshot())
            if hasattr(self._follower, "encoder") and hasattr(self._follower.encoder, "latest"):
                return extract_snapshot_position(self._follower.encoder.latest())
        return float(self.config.fallback_aperture)

    def get_observation(self) -> GripperObservation:
        """Read synchronized aperture, bilateral 6D forces, and optional tactile images."""
        if not self._connected:
            raise RuntimeError("XenseHardwareBackend must be connected via connect() before reading.")
        assert self._sensor_left is not None and self._sensor_right is not None

        now = time.monotonic()
        try:
            pos = self._read_gripper_pos()
            img_l, force_l = self._read_single_sensor(self._sensor_left)
            img_r, force_r = self._read_single_sensor(self._sensor_right)

            missing = (force_l is None) or (force_r is None)
            if self.config.read_tactile_images:
                missing = missing or (img_l is None) or (img_r is None)

            if missing:
                raise RuntimeError("Incomplete tactile sensor frame (None returned by xensesdk).")

            obs = GripperObservation(
                timestamp=now,
                gripper_pos=pos,
                force_left=force_l,
                force_right=force_r,
                tactile_left=img_l,
                tactile_right=img_r,
            )
            self._last_obs = obs
            self._consecutive_errors = 0
            return obs

        except Exception as exc:
            self._consecutive_errors += 1
            if (
                self._last_obs is not None
                and self._consecutive_errors < self.config.max_consecutive_read_errors
            ):
                # Mark is_stale=True so SafetyGuard & controller HOLD still and NEVER close blindly
                return GripperObservation(
                    timestamp=now,
                    gripper_pos=self._last_obs.gripper_pos,
                    force_left=self._last_obs.force_left.copy(),
                    force_right=self._last_obs.force_right.copy(),
                    tactile_left=(
                        self._last_obs.tactile_left.copy()
                        if self._last_obs.tactile_left is not None
                        else None
                    ),
                    tactile_right=(
                        self._last_obs.tactile_right.copy()
                        if self._last_obs.tactile_right is not None
                        else None
                    ),
                    is_stale=True,
                )
            raise RuntimeError(
                f"XenseHardwareBackend failed {self._consecutive_errors} consecutive sensor reads."
            ) from exc

    def send_target(self, target_pos: float) -> None:
        """Send a normalized aperture target ``[0.0, 1.0]`` (strictly no-op in ``dry_run``)."""
        if not self._connected:
            raise RuntimeError("XenseHardwareBackend is not connected.")
        clipped = float(np.clip(target_pos, 0.0, 1.0))
        if self.config.dry_run or self.config.sensor_only:
            self.last_dry_run_target = clipped
            return
        if self._impedance_ctrl is None:
            raise RuntimeError("ImpedanceController is not initialized.")
        self._impedance_ctrl.set_target(clipped)

    def move_smooth(
        self,
        target_pos: float,
        duration_s: float = 0.8,
        hz: float = 30.0,
        realtime: bool = True,
    ) -> None:
        """Smoothly ramp gripper aperture from current position to ``target_pos``."""
        if not self._connected:
            raise RuntimeError("XenseHardwareBackend is not connected.")
        clipped = float(np.clip(target_pos, 0.0, 1.0))
        if self.config.dry_run or self.config.sensor_only:
            self.last_dry_run_target = clipped
            return

        start_pos = self._read_gripper_pos()
        steps = max(1, int(round(max(duration_s, 0.05) * hz)))
        period = 1.0 / hz
        t_start = time.monotonic()
        for i in range(1, steps + 1):
            frac = i / steps
            self.send_target(start_pos + frac * (clipped - start_pos))
            if realtime and i < steps:
                rem = (t_start + i * period) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

    def step(self) -> None:
        """No-op on real hardware; wall-clock pacing is managed by ClosedLoopGraspController."""

    def close(self, *, emergency: bool = False) -> None:
        """Safely stop controller, disable motor, and release all hardware handles.

        When ``emergency=True`` (automatically set on exception exit), NO motion command
        (such as ``move_smooth``) is ever transmitted.
        """
        if (
            not emergency
            and self._connected
            and self.config.open_on_close
            and not self.config.dry_run
        ):
            try:
                self.move_smooth(self.config.open_on_close_target, duration_s=0.6)
            except Exception:
                pass

        if self._impedance_ctrl is not None:
            for method_name in ("stop", "close"):
                fn = getattr(self._impedance_ctrl, method_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
                    break
            self._impedance_ctrl = None

        if self._follower is not None:
            if self._motor_enabled:
                disable_fn = getattr(getattr(self._follower, "motor", None), "disable", None)
                if callable(disable_fn):
                    try:
                        disable_fn()
                    except Exception:
                        pass
                self._motor_enabled = False
            close_fn = getattr(self._follower, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._follower = None

        for attr in ("_sensor_left", "_sensor_right"):
            sensor = getattr(self, attr)
            if sensor is not None:
                release_fn = getattr(sensor, "release", None) or getattr(sensor, "close", None)
                if callable(release_fn):
                    try:
                        release_fn()
                    except Exception:
                        pass
                setattr(self, attr, None)

        self._connected = False
