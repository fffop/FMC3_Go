"""RoboDojo eval client entrypoint for Keypose Agent (XPolicyLab compliant)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parent
if str(POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT))

from core.agent_loop import KeyposeAgentLoop, VLMClientConfig, VLMUsageTracker, make_vlm_point_fn
from core.curobo_adapter import RoboDojoCuRoboAdapter
from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory
from core.moge_plugin import MoGe2GeometryEstimator, build_optional_moge_estimator
from core.mono_depth_plugin import MonoDepthEstimator, build_optional_mono_depth_estimator
from core.motion_executor import KeyposeMotionExecutor
from core.sam_plugin import SAM21Segmenter, build_optional_sam_segmenter
from core.vision_tools import CameraCalibration, VisionToolkit

# Process-wide singletons for optional local pure-RGB vision plugins (loaded once per process;
# stateless inference only, zero cross-episode memory).
_SAM_INITIALIZED: bool = False
_CACHED_SAM_SEGMENTER: SAM21Segmenter | None = None
_MONO_DEPTH_INITIALIZED: bool = False
_CACHED_MONO_DEPTH: MonoDepthEstimator | None = None
_MOGE_INITIALIZED: bool = False
_CACHED_MOGE: MoGe2GeometryEstimator | None = None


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


def _get_process_moge_estimator() -> MoGe2GeometryEstimator | None:
    global _MOGE_INITIALIZED, _CACHED_MOGE
    if not _MOGE_INITIALIZED:
        _CACHED_MOGE = build_optional_moge_estimator()
        _MOGE_INITIALIZED = True
    return _CACHED_MOGE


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
    # Dual-model split:
    #   - Brain (System 2 RUA coder): gemini-4-neon (strongest spatial/physical reasoning + tool use)
    #   - 2D Pointing specialist:     gemini-robotics-er-2-preview (fast, cheap, embodied pointing)
    api_base = os.environ.get("KEYPOSE_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai")
    api_key_env = os.environ.get("KEYPOSE_API_KEY_ENV", "GEMINI_API_KEY")
    model_name = os.environ.get("KEYPOSE_MODEL_NAME", "gemini-4-neon")
    point_model_name = os.environ.get("KEYPOSE_POINT_MODEL_NAME", "gemini-robotics-er-2-preview")

    ml = model_name.lower()
    is_g4 = "gemini-4" in ml or "neon" in ml or "argon" in ml
    is_pro = "pro" in ml
    is_flash = "flash" in ml and "robotics" not in ml
    default_in_usd = "3.0" if is_g4 else ("2.0" if is_pro else ("0.5" if is_flash else "1.0"))
    default_out_usd = "15.0" if is_g4 else ("12.0" if is_pro else ("3.0" if is_flash else "5.0"))
    max_budget_usd = float(os.environ.get("KEYPOSE_MAX_BUDGET_USD", "1.0"))

    vlm_cfg = VLMClientConfig(
        api_base=api_base,
        model_name=model_name,
        api_key_env=api_key_env,
        reasoning_effort=os.environ.get("KEYPOSE_REASONING_EFFORT", "medium") or None,
        input_usd_per_1m=float(os.environ.get("KEYPOSE_INPUT_USD_1M", default_in_usd)),
        output_usd_per_1m=float(os.environ.get("KEYPOSE_OUTPUT_USD_1M", default_out_usd)),
        max_budget_usd=max_budget_usd,
    )
    point_vlm_cfg = VLMClientConfig(
        api_base=api_base,
        model_name=point_model_name,
        api_key_env=api_key_env,
        reasoning_effort=None,
        input_usd_per_1m=1.0,
        output_usd_per_1m=5.0,
        max_budget_usd=max_budget_usd,
    )
    usage_tracker = VLMUsageTracker()
    # Strict RoboDojo Agent Track compliance: never inspect TASK_ENV.task_name or load
    # task-conditioned external demo files at evaluation time.
    demo_reader = EphemeralDemoReader(official_data_root=None)
    memory = EpisodeMemory()
    sam_seg = _get_process_sam_segmenter()
    mono_depth = _get_process_mono_depth_estimator()
    moge_est = _get_process_moge_estimator()
    vision = VisionToolkit(
        vlm_point_fn=make_vlm_point_fn(point_vlm_cfg, usage_tracker=usage_tracker),
        segment_fn=sam_seg,
        mono_depth_fn=mono_depth,
        multiview_fn=moge_est.reconstruct if moge_est is not None else None,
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

    def step_fn(joint_action: dict[str, Any]) -> dict[str, Any]:
        TASK_ENV.take_action(joint_action)
        return TASK_ENV.get_obs()

    try:
        agent.run_episode(
            initial_obs=obs,
            step_fn=step_fn,
            is_done_fn=lambda: bool(TASK_ENV.is_episode_end()),
            calibs=None,  # Dynamically derived from public ARX X5 constants + FK obs["state"]
            task_name_for_demo="",
            max_agent_turns=int(os.environ.get("KEYPOSE_MAX_TURNS", "60")),
        )
    except Exception as e:
        print(
            f"[KeyposeAgent] Episode aborted cleanly due to {type(e).__name__}: {e}\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
    finally:
        # Honest official-eval settlement: if the agent exited before TASK_ENV.is_episode_end()
        # (e.g., called finish_episode early, hit max_turns, or aborted), hold the current joint
        # pose with zero VLM calls until the environment reaches is_episode_end() so eval_env's
        # default `success=[True]` never produces a false positive.
        try:
            while not TASK_ENV.is_episode_end():
                cur = TASK_ENV.get_obs()
                st = cur.get("state") or {}
                if "left_arm_joint_state" not in st or "right_arm_joint_state" not in st:
                    break
                lg = float(np.asarray(st.get("left_ee_joint_state", [1.0])).reshape(-1)[0])
                rg = float(np.asarray(st.get("right_ee_joint_state", [1.0])).reshape(-1)[0])
                hold_act = {
                    "left_arm_joint_state": np.asarray(st["left_arm_joint_state"], dtype=np.float32).tolist(),
                    "right_arm_joint_state": np.asarray(st["right_arm_joint_state"], dtype=np.float32).tolist(),
                    "left_ee_joint_state": [float(np.clip(lg, 0.0, 1.0))],
                    "right_ee_joint_state": [float(np.clip(rg, 0.0, 1.0))],
                }
                TASK_ENV.take_action(hold_act)
        except Exception:
            pass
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
