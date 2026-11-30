"""RoboDojo eval client entrypoint for Keypose Agent (XPolicyLab compliant)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any

POLICY_ROOT = Path(__file__).resolve().parent
if str(POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT))

from core.agent_loop import KeyposeAgentLoop, VLMClientConfig, VLMUsageTracker, make_vlm_point_fn
from core.curobo_adapter import RoboDojoCuRoboAdapter
from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory
from core.mono_depth_plugin import MonoDepthEstimator, build_optional_mono_depth_estimator
from core.motion_executor import KeyposeMotionExecutor
from core.sam_plugin import SAM21Segmenter, build_optional_sam_segmenter
from core.vggt_plugin import VGGTMultiViewReconstructor, build_optional_vggt_reconstructor
from core.vision_tools import CameraCalibration, VisionToolkit

# Process-wide singletons for optional local pure-RGB vision plugins (loaded once per process;
# stateless inference only, zero cross-episode memory).
_SAM_INITIALIZED: bool = False
_CACHED_SAM_SEGMENTER: SAM21Segmenter | None = None
_MONO_DEPTH_INITIALIZED: bool = False
_CACHED_MONO_DEPTH: MonoDepthEstimator | None = None
_VGGT_INITIALIZED: bool = False
_CACHED_VGGT: VGGTMultiViewReconstructor | None = None


def _get_process_sam_segmenter() -> SAM21Segmenter | None:
    global _SAM_INITIALIZED, _CACHED_SAM_SEGMENTER
    if not _SAM_INITIALIZED:
        _CACHED_SAM_SEGMENTER = build_optional_sam_segmenter()
        _SAM_INITIALIZED = True
    return _CACHED_SAM_SEGMENTER


def _get_process_mono_depth_estimator() -> MonoDepthEstimator | None:
    global _MONO_DEPTH_INITIALIZED, _CACHED_MONO_DEPTH
    if not _MONO_DEPTH_INITIALIZED:
        _CACHED_MONO_DEPTH = build_optional_mono_depth_estimator()
        _MONO_DEPTH_INITIALIZED = True
    return _CACHED_MONO_DEPTH


def _get_process_vggt_reconstructor() -> VGGTMultiViewReconstructor | None:
    global _VGGT_INITIALIZED, _CACHED_VGGT
    if not _VGGT_INITIALIZED:
        _CACHED_VGGT = build_optional_vggt_reconstructor()
        _VGGT_INITIALIZED = True
    return _CACHED_VGGT


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Runs one isolated episode with strict per-episode reset and joint-space execution."""
    robot_manager = getattr(TASK_ENV, "robot_manager", None)
    if robot_manager is None:
        # Offline XPolicyLab EVAL_ENV_TYPE=debug TestEnv path (exercises WS server/client & image decode).
        model_client.call(func_name="reset")
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            for act in actions:
                if TASK_ENV.is_episode_end():
                    break
                TASK_ENV.take_action(act)
        return

    env_idx = int(getattr(TASK_ENV, "env_idx", 0))
    planner = RoboDojoCuRoboAdapter(robot_manager, env_idx=env_idx)
    executor = KeyposeMotionExecutor(planner)
    model_name = os.environ.get("KEYPOSE_MODEL_NAME", "gemini-robotics-er-2-preview")
    is_flash = "flash" in model_name.lower() and "robotics" not in model_name.lower()
    vlm_cfg = VLMClientConfig(
        api_base=os.environ.get("KEYPOSE_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai"),
        model_name=model_name,
        api_key_env=os.environ.get("KEYPOSE_API_KEY_ENV", "GEMINI_API_KEY"),
        reasoning_effort=os.environ.get("KEYPOSE_REASONING_EFFORT", "medium") or None,
        input_usd_per_1m=float(os.environ.get("KEYPOSE_INPUT_USD_1M", "0.5" if is_flash else "1.0")),
        output_usd_per_1m=float(os.environ.get("KEYPOSE_OUTPUT_USD_1M", "3.0" if is_flash else "5.0")),
        max_budget_usd=float(os.environ.get("KEYPOSE_MAX_BUDGET_USD", "1.5")),
    )
    usage_tracker = VLMUsageTracker()
    demo_root = os.environ.get("KEYPOSE_OFFICIAL_DEMO_ROOT") or None
    demo_reader = EphemeralDemoReader(official_data_root=demo_root)
    memory = EpisodeMemory()
    sam_seg = _get_process_sam_segmenter()
    mono_depth = _get_process_mono_depth_estimator()
    vggt_rec = _get_process_vggt_reconstructor()
    vision = VisionToolkit(
        vlm_point_fn=make_vlm_point_fn(vlm_cfg, usage_tracker=usage_tracker),
        segment_fn=sam_seg,
        mono_depth_fn=mono_depth,
        multiview_fn=vggt_rec.reconstruct if vggt_rec is not None else None,
    )
    agent = KeyposeAgentLoop(
        executor,
        vision,
        demo_reader,
        memory,
        vlm_cfg=vlm_cfg,
        usage_tracker=usage_tracker,
    )

    obs = TASK_ENV.get_obs()
    task_name = str(getattr(TASK_ENV, "task_name", "") or "")

    def step_fn(joint_action: dict[str, Any]) -> dict[str, Any]:
        TASK_ENV.take_action(joint_action)
        return TASK_ENV.get_obs()

    try:
        agent.run_episode(
            initial_obs=obs,
            step_fn=step_fn,
            is_done_fn=lambda: bool(TASK_ENV.is_episode_end()),
            calibs=None,  # Dynamically derived from public ARX X5 constants + FK obs["state"]
            task_name_for_demo=task_name,
            max_agent_turns=int(os.environ.get("KEYPOSE_MAX_TURNS", "60")),
        )
    except Exception as e:
        print(
            f"[KeyposeAgent] Episode aborted cleanly due to {type(e).__name__}: {e}\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
    finally:
        agent.reset()


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    """Single-env sequential policy (`eval_batch: false` in deploy.yml).

    If invoked with a batched environment where `num_envs > 1`, fail loudly with a
    clear message instead of silently leaving env 1..N idle.
    """
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise NotImplementedError(
            f"FMC3_Go is configured with eval_batch: false (got num_envs={num_envs}). "
            "Run with num_envs=1 / eval_batch=false."
        )
    eval_one_episode(TASK_ENV, model_client)
