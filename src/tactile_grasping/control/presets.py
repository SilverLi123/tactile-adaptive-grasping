"""Hardware YAML profiles, checkpoint auto-discovery, and object stiffness presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from tactile_grasping.control.xense_backend import GripperSide, ImageRotateMode

DEFAULT_CONFIG_PATH = Path("configs") / "real_hardware.yaml"
DEFAULT_RUNS_DIR = Path("outputs") / "runs"


@dataclass(frozen=True)
class ObjectPreset:
    """Predefined real-world test object with recommended safety force envelope."""

    key: str
    display_name: str
    category: str
    soft_force_limit: float
    hard_force_limit: float
    max_close_step: float = 0.015


OBJECT_PRESETS: tuple[ObjectPreset, ...] = (
    ObjectPreset("raw_egg", "生鸡蛋 (raw_egg)", "unseen_fragile", 3.5, 5.0, 0.012),
    ObjectPreset("grape_tomato", "圣女果/葡萄 (grape_tomato)", "unseen_fragile", 2.5, 4.0, 0.010),
    ObjectPreset("paper_cup", "空纸杯 (paper_cup)", "unseen_soft", 2.5, 4.0, 0.012),
    ObjectPreset("soft_sponge", "软面包/海绵 (soft_sponge)", "unseen_soft", 2.5, 4.0, 0.012),
    ObjectPreset("plastic_bottle", "塑料瓶 (plastic_bottle)", "unseen_rigid", 5.0, 7.0, 0.015),
    ObjectPreset("rigid_block", "刚性块/零件 (rigid_block)", "unseen_rigid", 6.0, 8.0, 0.015),
)

OBJECT_PRESET_MAP: dict[str, ObjectPreset] = {p.key: p for p in OBJECT_PRESETS}


@dataclass(frozen=True)
class RealHardwareProfile:
    """Persistent lab-bench hardware configuration stored in ``configs/real_hardware.yaml``."""

    side: GripperSide = "right"
    mcu_device: str | None = None
    left_sensor: str | int = 0
    right_sensor: str | int = 1
    swap_fingers: bool = False
    image_rotate: ImageRotateMode = "auto_ccw90"
    bgr_to_rgb: bool = True
    control_hz: float = 30.0
    initial_open: float = 0.85
    calibration_frames: int = 10
    grasp_seconds: float = 4.0
    hold_seconds: float = 3.0
    approach_mode: str = "pre_contact_assist"
    approach_step: float = 0.006
    action_mode: str = "first_step"
    anchor_mode: str = "commanded"
    soft_force_limit: float = 4.0
    hard_force_limit: float = 6.0
    max_close_step: float = 0.015
    pos_min: float = 0.02
    pos_max: float = 0.98
    device: str = "auto"
    force_scale: float = 1.0
    record_diagnostics: bool = True
    output_dir: str = "outputs/real_eval"


@dataclass(frozen=True)
class DiscoveredPolicy:
    """Metadata for an auto-discovered checkpoint or built-in rule baseline."""

    name: str
    arch: str
    history_len: int
    horizon: int
    uses_images: bool
    uses_force: bool
    current_state_only: bool
    checkpoint_path: Path | None = None
    baseline_key: str | None = None

    @property
    def summary_tag(self) -> str:
        if self.baseline_key is not None:
            return f"rule baseline ({self.arch})"
        modalities: list[str] = []
        if self.uses_images:
            modalities.append("图像")
        if self.uses_force:
            modalities.append("力")
        mod_str = "+".join(modalities) if modalities else "仅开合度"
        cso_str = ", CSO" if self.current_state_only else ""
        return f"{self.arch}, H={self.history_len}{cso_str}, {mod_str}"


def save_hardware_profile(
    profile: RealHardwareProfile,
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> Path:
    """Write ``RealHardwareProfile`` to a human-editable YAML file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(profile)
    out.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out


def load_hardware_profile(path: str | Path = DEFAULT_CONFIG_PATH) -> RealHardwareProfile:
    """Load ``RealHardwareProfile`` from YAML (returns defaults if file does not exist)."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return RealHardwareProfile()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    valid_fields = set(RealHardwareProfile.__dataclass_fields__.keys())
    filtered: dict[str, Any] = {k: v for k, v in raw.items() if k in valid_fields}
    return RealHardwareProfile(**filtered)


def discover_policies(
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    include_baselines: bool = True,
) -> list[DiscoveredPolicy]:
    """Scan ``runs_dir/**/best.pt`` and inspect checkpoint headers without loading full graphs."""
    root = Path(runs_dir)
    found: list[DiscoveredPolicy] = []

    if root.exists():
        for ckpt in sorted(root.rglob("best.pt")):
            try:
                payload = torch.load(ckpt, map_location="cpu", weights_only=True)
                pcfg = payload.get("policy_config", {})
                arch = str(pcfg.get("arch", "unknown"))
                history_len = int(pcfg.get("history_len", 4))
                horizon = int(pcfg.get("horizon", 4))
                cso = bool(pcfg.get("current_state_only", False))
                uses_images = arch in ("cnn_mlp", "cnn_gru", "res_cnn_gru", "res_multimodal_gru")
                uses_force = arch in ("force_gru", "res_force_gru", "res_multimodal_gru")
                rel_name = ckpt.parent.relative_to(root).as_posix()
                found.append(
                    DiscoveredPolicy(
                        name=rel_name,
                        arch=arch,
                        history_len=history_len,
                        horizon=horizon,
                        uses_images=uses_images,
                        uses_force=uses_force,
                        current_state_only=cso,
                        checkpoint_path=ckpt,
                    )
                )
            except Exception:
                continue

    if include_baselines:
        found.append(
            DiscoveredPolicy(
                name="force_threshold",
                arch="rule_force_threshold",
                history_len=1,
                horizon=1,
                uses_images=False,
                uses_force=True,
                current_state_only=True,
                baseline_key="force_threshold",
            )
        )
        found.append(
            DiscoveredPolicy(
                name="open_loop_blind",
                arch="rule_open_loop",
                history_len=1,
                horizon=1,
                uses_images=False,
                uses_force=False,
                current_state_only=True,
                baseline_key="open_loop_blind",
            )
        )
    return found


def resolve_model_spec(
    model_spec: str,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
) -> tuple[Path | None, str | None, str]:
    """Resolve a short name (``ms_h1_force_gru``), baseline name, or explicit ``.pt`` path.

    Returns ``(checkpoint_path, baseline_key, display_name)``.
    """
    spec = model_spec.strip()
    if spec in ("force_threshold", "open_loop_blind"):
        return None, spec, spec

    direct = Path(spec)
    if direct.is_file():
        return direct, None, direct.parent.name

    candidate = Path(runs_dir) / spec / "best.pt"
    if candidate.is_file():
        return candidate, None, spec

    raise FileNotFoundError(
        f"Cannot resolve model '{model_spec}'. Provide a baseline ('force_threshold', "
        f"'open_loop_blind'), a folder name under {runs_dir}, or a valid .pt file path."
    )
