"""Multi-model offline evaluation, per-task breakdown, and unseen-object comparison."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from tactile_grasping.data import DatasetSplit, TactileGraspDataset
from tactile_grasping.models import TactileGraspPolicy
from tactile_grasping.train.trainer import (
    EvalMetrics,
    LossType,
    compute_metrics_from_arrays,
    evaluate_policy,
    load_checkpoint,
    resolve_device,
)


@dataclass(frozen=True)
class ModelEvalReport:
    """Overall and per-task evaluation metrics for one model (or baseline)."""

    name: str
    arch: str
    checkpoint_path: str | None
    overall: EvalMetrics
    by_task: dict[str, EvalMetrics]


@dataclass(frozen=True)
class SegmentTrace:
    """Ground-truth and multi-model predictions on one representative grasp segment."""

    task_name: str
    episode_index: int
    side: str
    segment_type: str | None
    targets: np.ndarray
    predictions: dict[str, np.ndarray]


@dataclass(frozen=True)
class ComparisonReport:
    """Unified multi-model evaluation report across overall dataset and individual tasks."""

    processed_dir: Path
    split: DatasetSplit
    tasks: list[str]
    models: list[ModelEvalReport]
    segment_traces: list[SegmentTrace]


def _build_segment_spans(dataset: TactileGraspDataset) -> list[tuple[dict[str, Any], int, int]]:
    """Return (segment_meta, start_sample_idx, end_sample_idx) for every active segment."""
    spans: list[tuple[dict[str, Any], int, int]] = []
    cursor = 0
    for meta in dataset.segments:
        usable_len = int(meta["num_frames"]) - dataset.trim_end_frames - dataset.horizon
        if usable_len <= 0:
            continue
        spans.append((meta, cursor, cursor + usable_len))
        cursor += usable_len
    if cursor != len(dataset):
        raise RuntimeError(
            f"Sample span count ({cursor}) does not match dataset length ({len(dataset)})."
        )
    return spans


def _compute_norm_loss(
    policy: TactileGraspPolicy | None,
    preds: np.ndarray,
    targets: np.ndarray,
    loss_type: LossType,
) -> float:
    """Compute normalized loss on a subset of physical-scale predictions/targets."""
    if policy is None or len(targets) == 0:
        return float("nan")
    loss_fn: nn.Module = nn.SmoothL1Loss() if loss_type == "smooth_l1" else nn.MSELoss()
    mean = policy.action_mean.detach().cpu().numpy()
    std = policy.action_std.detach().cpu().numpy()
    pred_norm = torch.from_numpy(((preds - mean) / std).astype(np.float32))
    tgt_norm = torch.from_numpy(((targets - mean) / std).astype(np.float32))
    return float(loss_fn(pred_norm, tgt_norm).item())


def _compute_by_task_metrics(
    spans: list[tuple[dict[str, Any], int, int]],
    preds: np.ndarray,
    targets: np.ndarray,
    policy: TactileGraspPolicy | None,
    loss_type: LossType,
    active_threshold: float,
) -> dict[str, EvalMetrics]:
    """Slice predictions/targets by task_name and compute EvalMetrics per task."""
    indices_by_task: dict[str, list[np.ndarray]] = {}
    for meta, start, end in spans:
        task_name = str(meta["task_name"])
        indices_by_task.setdefault(task_name, []).append(np.arange(start, end, dtype=np.int64))

    by_task: dict[str, EvalMetrics] = {}
    for task_name in sorted(indices_by_task):
        idx = np.concatenate(indices_by_task[task_name], axis=0)
        task_preds = preds[idx]
        task_targets = targets[idx]
        task_loss = _compute_norm_loss(policy, task_preds, task_targets, loss_type)
        by_task[task_name] = compute_metrics_from_arrays(
            preds=task_preds,
            targets=task_targets,
            norm_loss=task_loss,
            active_threshold=active_threshold,
        )
    return by_task


def evaluate_by_task(
    policy: TactileGraspPolicy,
    dataset: TactileGraspDataset,
    device: str | torch.device = "auto",
    batch_size: int = 64,
    loss_type: LossType = "smooth_l1",
    active_threshold: float = 0.001,
    num_workers: int = 0,
    show_progress: bool = False,
) -> tuple[EvalMetrics, dict[str, EvalMetrics], np.ndarray, np.ndarray]:
    """Evaluate a single policy overall and broken down by task_name in one pass."""
    torch_device = resolve_device(device) if isinstance(device, str) else device
    policy = policy.to(torch_device)
    spans = _build_segment_spans(dataset)

    eval_out = evaluate_policy(
        policy=policy,
        dataset=dataset,
        device=torch_device,
        batch_size=batch_size,
        loss_type=loss_type,
        active_threshold=active_threshold,
        num_workers=num_workers,
        return_predictions=True,
        show_progress=show_progress,
        progress_desc=f"Eval [{policy.config.arch}]",
    )
    assert isinstance(eval_out, tuple)
    overall_metrics, preds, targets = eval_out

    by_task = _compute_by_task_metrics(
        spans=spans,
        preds=preds,
        targets=targets,
        policy=policy,
        loss_type=loss_type,
        active_threshold=active_threshold,
    )
    return overall_metrics, by_task, preds, targets


def compare_checkpoints(
    checkpoints: dict[str, str | Path],
    processed_dir: str | Path,
    split: DatasetSplit = "val",
    use_diff: bool = True,
    trim_end_frames: int = 0,
    allowed_segment_types: Sequence[str] | None = None,
    min_bilateral_run: int = 0,
    batch_size: int = 64,
    loss_type: LossType = "smooth_l1",
    active_threshold: float = 0.001,
    cache_in_memory: bool = False,
    num_workers: int = 0,
    device: str = "auto",
    show_progress: bool = False,
) -> ComparisonReport:
    """Evaluate multiple saved checkpoints on the same processed dataset and build a report."""
    if not checkpoints:
        raise ValueError("checkpoints mapping must not be empty.")

    torch_device = resolve_device(device)
    proc_path = Path(processed_dir)

    # Load all checkpoints first and verify shared history_len / horizon for fair comparison
    loaded_models: list[tuple[str, Path, TactileGraspPolicy]] = []
    shared_history: int | None = None
    shared_horizon: int | None = None

    for name, ckpt_path in checkpoints.items():
        path = Path(ckpt_path)
        policy, _ = load_checkpoint(path, device=torch_device)
        if shared_history is None:
            shared_history = policy.config.history_len
            shared_horizon = policy.config.horizon
        elif (
            policy.config.history_len != shared_history
            or policy.config.horizon != shared_horizon
        ):
            raise ValueError(
                f"Checkpoint '{name}' has (history_len={policy.config.history_len}, "
                f"horizon={policy.config.horizon}), expected ({shared_history}, {shared_horizon})."
            )
        loaded_models.append((name, path, policy))

    assert shared_history is not None and shared_horizon is not None

    needs_tactile = any(p.config.arch != "no_tactile" for _, _, p in loaded_models)
    dataset = TactileGraspDataset(
        processed_dir=proc_path,
        split=split,
        history_len=shared_history,
        horizon=shared_horizon,
        use_diff=use_diff,
        trim_end_frames=trim_end_frames,
        allowed_segment_types=allowed_segment_types,
        min_bilateral_run=min_bilateral_run,
        cache_in_memory=cache_in_memory,
        show_progress=show_progress,
        load_tactile=needs_tactile,
        return_raw_uint8=needs_tactile,
    )
    if len(dataset) == 0:
        raise ValueError(
            f"No evaluation samples found in {proc_path} (split='{split}')."
        )

    spans = _build_segment_spans(dataset)
    tasks = sorted({str(meta["task_name"]) for meta, _, _ in spans})

    # Always include the trivial zero predictor as the reference floor
    targets_all = dataset.get_all_target_deltas()
    zeros = np.zeros_like(targets_all, dtype=np.float32)
    zero_overall = compute_metrics_from_arrays(
        preds=zeros,
        targets=targets_all,
        norm_loss=float("nan"),
        active_threshold=active_threshold,
    )
    zero_by_task = _compute_by_task_metrics(
        spans=spans,
        preds=zeros,
        targets=targets_all,
        policy=None,
        loss_type=loss_type,
        active_threshold=active_threshold,
    )

    reports: list[ModelEvalReport] = [
        ModelEvalReport(
            name="zero_baseline",
            arch="zero",
            checkpoint_path=None,
            overall=zero_overall,
            by_task=zero_by_task,
        )
    ]

    preds_by_model: dict[str, np.ndarray] = {}
    for name, path, policy in loaded_models:
        overall, by_task, preds, _ = evaluate_by_task(
            policy=policy,
            dataset=dataset,
            device=torch_device,
            batch_size=batch_size,
            loss_type=loss_type,
            active_threshold=active_threshold,
            num_workers=num_workers,
            show_progress=show_progress,
        )
        reports.append(
            ModelEvalReport(
                name=name,
                arch=policy.config.arch,
                checkpoint_path=str(path),
                overall=overall,
                by_task=by_task,
            )
        )
        preds_by_model[name] = preds

    # Collect one representative segment trace per task (prefer object_grasp if present)
    segment_traces: list[SegmentTrace] = []
    for task_name in tasks:
        task_spans = [sp for sp in spans if str(sp[0]["task_name"]) == task_name]
        chosen = next(
            (sp for sp in task_spans if sp[0].get("segment_type") == "object_grasp"),
            task_spans[0],
        )
        meta, start, end = chosen
        segment_traces.append(
            SegmentTrace(
                task_name=task_name,
                episode_index=int(meta["episode_index"]),
                side=str(meta["side"]),
                segment_type=meta.get("segment_type"),
                targets=targets_all[start:end].copy(),
                predictions={m_name: arr[start:end].copy() for m_name, arr in preds_by_model.items()},
            )
        )

    return ComparisonReport(
        processed_dir=proc_path,
        split=split,
        tasks=tasks,
        models=reports,
        segment_traces=segment_traces,
    )


def _fmt_metric_row(name: str, arch: str, m: EvalMetrics) -> str:
    loss_str = "-" if math.isnan(m.loss) else f"{m.loss:.4f}"
    return (
        f"| {name} | `{arch}` | {loss_str} | `{m.mae_step1:.6f}` | `{m.mae_all:.6f}` | "
        f"**`{m.active_mae:.6f}`** | **{100.0 * m.active_sign_acc:.1f}%** | "
        f"{m.num_active_samples}/{m.num_samples} |"
    )


def format_markdown_table(report: ComparisonReport) -> str:
    """Format a ComparisonReport into a clean Markdown report with overall and per-task tables."""
    header = (
        "| Model | Arch | Norm Loss | MAE (step 1) | MAE (all) | "
        "Active MAE | Active Sign Acc | Active / Total |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [
        f"# Evaluation Report: `{report.processed_dir.name}` (split=`{report.split}`)",
        "",
        "## Overall Metrics",
        "",
        header,
    ]
    for model in report.models:
        lines.append(_fmt_metric_row(model.name, model.arch, model.overall))

    if len(report.tasks) > 1:
        lines.extend(["", "## Per-Task Breakdown"])
        for task in report.tasks:
            lines.extend(["", f"### `{task}`", "", header])
            for model in report.models:
                if task in model.by_task:
                    lines.append(_fmt_metric_row(model.name, model.arch, model.by_task[task]))

    return "\n".join(lines) + "\n"


def _sanitize_metrics(m: EvalMetrics) -> dict[str, Any]:
    raw = asdict(m)
    if isinstance(raw["loss"], float) and math.isnan(raw["loss"]):
        raw["loss"] = None
    return raw


def report_to_json_dict(report: ComparisonReport) -> dict[str, Any]:
    """Convert a ComparisonReport into a JSON-serializable dictionary."""
    return {
        "processed_dir": str(report.processed_dir),
        "split": report.split,
        "tasks": list(report.tasks),
        "models": [
            {
                "name": m.name,
                "arch": m.arch,
                "checkpoint_path": m.checkpoint_path,
                "overall": _sanitize_metrics(m.overall),
                "by_task": {t: _sanitize_metrics(tm) for t, tm in m.by_task.items()},
            }
            for m in report.models
        ],
    }
