"""Behavior-cloning training and offline evaluation utilities."""

from tactile_grasping.train.evaluator import (
    ComparisonReport,
    ModelEvalReport,
    SegmentTrace,
    compare_checkpoints,
    evaluate_by_task,
    format_markdown_table,
    report_to_json_dict,
)
from tactile_grasping.train.trainer import (
    EvalMetrics,
    LossType,
    TrainConfig,
    TrainResult,
    compute_metrics_from_arrays,
    evaluate_policy,
    evaluate_zero_baseline,
    load_checkpoint,
    prepare_tactile_batch,
    resolve_device,
    save_checkpoint,
    set_seed,
    train_policy,
)

__all__ = [
    "ComparisonReport",
    "EvalMetrics",
    "LossType",
    "ModelEvalReport",
    "SegmentTrace",
    "TrainConfig",
    "TrainResult",
    "compare_checkpoints",
    "compute_metrics_from_arrays",
    "evaluate_by_task",
    "evaluate_policy",
    "evaluate_zero_baseline",
    "format_markdown_table",
    "load_checkpoint",
    "prepare_tactile_batch",
    "report_to_json_dict",
    "resolve_device",
    "save_checkpoint",
    "set_seed",
    "train_policy",
]
