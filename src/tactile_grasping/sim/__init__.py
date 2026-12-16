"""MuJoCo multi-stiffness adaptive grasping simulation package."""

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

from tactile_grasping.sim.benchmark import (
    ALL_OBJECT_TYPES,
    EpisodeResult,
    PolicySimSummary,
    run_grasp_and_lift_episode,
    run_sim_benchmark,
    save_benchmark_outputs,
    save_video_mp4,
    summarize_outcomes,
)
from tactile_grasping.sim.mujoco_env import EpisodeOutcome, MuJoCoGraspEnv, SimConfig
from tactile_grasping.sim.scene import (
    GripperBindings,
    GripperModel,
    GripperSide,
    HALF_STROKE_M,
    MAX_APERTURE_M,
    ObjectSpec,
    ObjectType,
    XTAC_RS00_MAX_RAD,
    build_grasp_scene_xml,
    compile_grasp_model,
    sample_object_spec,
)

__all__ = [
    "ALL_OBJECT_TYPES",
    "EpisodeOutcome",
    "EpisodeResult",
    "GripperBindings",
    "GripperModel",
    "GripperSide",
    "HALF_STROKE_M",
    "MAX_APERTURE_M",
    "MuJoCoGraspEnv",
    "ObjectSpec",
    "ObjectType",
    "PolicySimSummary",
    "SimConfig",
    "XTAC_RS00_MAX_RAD",
    "build_grasp_scene_xml",
    "compile_grasp_model",
    "run_grasp_and_lift_episode",
    "run_sim_benchmark",
    "sample_object_spec",
    "save_benchmark_outputs",
    "save_video_mp4",
    "summarize_outcomes",
]
