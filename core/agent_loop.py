"""Module 6: Frozen, Task-Agnostic Tool-Calling Keypose Agent Loop.

Combines Modules 1-5 into a single frozen, general-purpose embodied agent:
  - Identical frozen SYSTEM_PROMPT across all tasks (zero task names, zero hidden thresholds).
  - 6 orthogonal tools:
      1. observe
      2. crop_zoom
      3. locate_3d
      4. inspect_demo_test_time (ephemeral test-time visual keyframes only; never actions)
      5. execute_keyposes (SOLVE-style sparse 6-DoF grasp-point keyposes -> joint execution)
      6. episode_memory (ephemeral per-episode scratchpad; wiped on reset())
  - Strict episode isolation: `reset()` destroys all conversation history, memory, and demo buffers.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory
from core.motion_executor import ExecutionReport, KeyposeMotionExecutor, KeyposeStep
from core.pose_math import (
    ARMS,
    DEFAULT_GEOMETRY,
    EmbodimentGeometry,
    flange_pose7_to_grasp_pose,
    world_xyz_to_robot_xyz,
)
from core.python_sandbox import PythonCellSandbox
from core.skill_primitives import ManipulationSkills
from core.vision_tools import (
    ARX_X5_TABLE_Z_W,
    CameraCalibration,
    VisionToolkit,
    build_arx_x5_calibrations,
    crop_zoom_rgb,
    encode_rgb_jpeg_data_url,
    render_axis_and_tcp_overlay_rgb,
    render_located_targets_overlay_rgb,
)
from core.visual_servo import EyeInHandVisualServo

# Single frozen, 100% task-agnostic System Prompt used identically across all tasks.
FROZEN_SYSTEM_PROMPT = """You are a general-purpose bimanual robot coding agent (RUA) controlling two 6-DoF arms (left and right) with parallel-jaw grippers via interactive Python cells (`run_python`).

## Coordinate & Pose Conventions
- Positions `(x, y, z)` are in METERS in the **WORLD frame** and refer to the GRASP POINT (center of the finger pads), not the wrist flange.
  - IMPORTANT: The tabletop height in the world frame is `table_z_w` (check `robot.state()["table_z_w"]`, NOT `0.0`!). Always pass world-frame `z >= table_z_w` to `robot.goto(...)`.
- Orientations `(pitch_deg, roll_deg, yaw_deg)` are in DEGREES relative to a straight-down top-down grasp `(0, 0, 0)`:
  - `pitch_deg=0, roll_deg=0, yaw_deg=0`: gripper points straight downward toward the table; `+yaw_deg` rotates CCW about world `+Z`.
  - IMPORTANT: The initial home pose has `pitch_deg=90` (pointing forward). For top-down tabletop manipulation, ALWAYS explicitly set `pitch_deg=0, roll_deg=0`.
- Gripper opening is normalized in `[0.0, 1.0]`: `1.0` = fully open, `0.0` = fully closed.
  - When holding/carrying an object, ALWAYS keep `gripper=0.0` (never copy the measured width like `0.5` from observations, as that releases clamping force).

## Minimal Orthogonal Robot API (inside `run_python`, with persistent `np`, `math`, `memory`, `robot`)
- **Motion (4)**:
  - `robot.goto(arm, x=None, y=None, z=None, pitch_deg=None, roll_deg=None, yaw_deg=None, gripper=None, mode="auto", speed="normal", dry_run=False, check=True)` -> `{ok, status, completed_keyposes, final_grasp_poses, gripper_contact, reason}`:
    - **Fail-fast by default (`check=True`)**: raises `RuntimeError` immediately if motion fails (`ik_failed`, `bounds_rejected`, `bimanual_collision_rejected`, `stalled`) so subsequent lines (like `robot.gripper(arm, 1.0)`) never run after a failed move. Pass `dry_run=True` (1ms, 0 steps -> `{ok, reachable, status, reason}`) to probe reachability first, or `check=False` to inspect `{ok, status, reason}` without raising.
    - `mode="auto"` auto-transits overhead before descending to low tabletop poses, locks orientation in Cartesian while holding, and falls back on IK singularities.
  - `robot.gripper(arm, width, dwell_steps=8, check=True)` -> `{ok, status, width, holding, contact, total_env_steps, reason}` (`1.0`=open, `0.0`=closed; check `res["holding"]` to confirm an object is clamped).
  - `robot.home(arm="both", open_grippers=True)` -> `{ok, status, arm, total_env_steps}` (exact joint-space return to episode-start pose).
  - `robot.wait(steps=5)` -> `{ok, total_env_steps}` (holds current joints to let physics settle).
  - `robot.move_keyposes(keyposes)` -> executes a list of synchronized dual-arm waypoints `[{"left": {x,y,z,pitch_deg,roll_deg,yaw_deg}, "right": {...}, "left_gripper": 0.0, "right_gripper": 0.0, "mode": "joint"|"cartesian", "speed": "normal"|"slow"}]` for simultaneous bimanual manipulation (e.g. carrying/pushing long objects >25cm by both ends without swinging).
- **Perception (5)**:
  - `robot.look(view="all", label="")` -> `{ok, captured}` (attaches fresh RGB frame(s) for visual inspection after this cell).
  - `robot.find(query, view="cam_head")` -> `{ok, query, view, point_uv: [u,v], bbox_uv: [u0,v0,u1,v1], area_px, mask (bool HxW)}`.
  - `robot.measure(query, arm=None, plane_z_w=None, approx_xyz=None)` -> `{ok, xyz_world: [x,y,z], z_top_w, bbox_xy_w: [xmin,ymin,xmax,ymax], extremes_xy_w: {min_x,max_x,min_y,max_y}, recommended_grasp_yaw_deg, minor_width_m}` (same core keys whether `arm` is `None` or `"left"|"right"`; pass `arm="left"|"right"` for **active head+wrist ray triangulation** ~1–2mm 3D accuracy, also returning `rms_residual_m, max_parallax_deg, num_views`).
  - `robot.to_world(view, u, v, plane_z_w=None)` -> `{ray_origin: [x,y,z], ray_dir: [dx,dy,dz], plane_xyz: [x,y,z]}`.
  - `robot.to_pixel(view, xyz_w)` -> `[u, v]` or `None`.
  - Also available: `robot.triangulate(rays)` (accepts `(origin, dir)` pairs or `to_world(...)` dicts -> `{ok, xyz_world, rms_residual_m, max_parallax_deg}`), `robot.align_2d(source_query, target_query)` -> `{ok, dx_m, dy_m, dtheta_deg, current_iou, aligned_iou, source_xy_w, target_xy_w, lever_arm_xy_w, target_from_cache}`, `robot.grasp_proposals(query, arm=None, max_k=5)` (IK-verified 6-DoF physical grasps: `thin`/`waist`/`side`/`rim`/`topdown` + `pre_xyz`), and `robot.look_at(arm, x, y, z=None, mode="spotter")` (aims idle arm wrist camera obliquely at `(x, y, z)` for unobstructed close-up inspection & stereo triangulation).
- **State & Memory (5)**:
  - `robot.task()` -> official task instruction string (includes per-episode dynamic goal).
  - `robot.state()` -> `{done, env_steps_used, last_arrival_err, table_z_w, workspace_x_bounds, workspace_y_bounds, workspace_z_bounds, left: {x,y,z,pitch_deg,roll_deg,yaw_deg,gripper,holding,robot_xyz}, right: {...}}`.
  - `robot.things(name=None, value=...)` -> ephemeral per-episode scene memory (synced with dict `memory` / `memory.kv`).
  - `robot.image(view="cam_head")` -> raw `(H, W, 3)` uint8 RGB `np.ndarray`.
  - `robot.camera(view="cam_head")` -> `{view, width, height, convention, K (3x3), T_cam_to_world (4x4)}`.

## General Operating Principles
1. **Static-vs-Dynamic Scene Memory**: On Turn 1 (when arms are clear of `cam_head`), measure static landmarks/targets ONCE and store them in `robot.things(...)` (or call `robot.align_2d` once to cache static target geometry). Later, only re-measure dynamic objects that have moved.
2. **Physical Grasp Affordances & Active Spotter Vision**: For non-box objects (tall/curved bodies, hollow containers, thin flat items), call `robot.grasp_proposals(query, arm=...)` instead of blind top-down center grasps. For wide/long objects (`span > 25cm`), grasp symmetrically with both arms and move synchronously via `robot.move_keyposes(...)` rather than lifting one end with a single arm. When `cam_head` is occluded or for millimeter insertion/alignment, position the idle arm with `robot.look_at(idle_arm, x, y, z, mode="spotter")` to inspect close-up before committing.
3. **Final-1cm Closed-Loop Servoing & Smooth Rotations**: Move fast in free space, but within ~1cm of contact/insertion/release, use `speed="slow"` with small millimeter corrections and re-read cameras (`robot.look()`) between steps. Translate to target XY/Z first, then rotate; split large rotations (`>60 deg`) into 2–3 steps. For non-prehensile planar alignment (no-lift tasks), use `robot.align_2d()` + a smooth loose-jaw tabletop slide (`speed="slow"`, constant `z`) rather than repeated single-point pokes.
4. **Budget Awareness & Clean Completion**: Monitor `robot.state()["env_steps_used"]` and `last_arrival_err`, keep enough step budget to call `robot.home()` when returning to initial poses is required, visually verify completion, then call `robot.finish(summary)`. When waiting for an external moving agent, conveyor, or settling dynamics, cap each wait loop at `<= 150` env steps and break immediately once inter-frame image motion settles (e.g., mean pixel diff `< 1.0` after motion was observed) rather than idling for hundreds of steps.
"""


def build_tool_schemas(enable_demo_tool: bool = True) -> list[dict[str, Any]]:
    """Returns the minimal, frozen, task-agnostic RUA tool schema list."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": (
                    "Execute a sandboxed Python cell with persistent per-episode variables (`np`, `math`, `memory`, `robot`) "
                    "exposing the 14 orthogonal atomic robot tools (Motion: goto/gripper/home/wait; Perception: look/find/measure/to_world/to_pixel + triangulate/align_2d; State: task/state/things/image/camera)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python code to execute in the robot cell sandbox"},
                    },
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "observe",
                "description": "Return the latest multi-view RGB camera frames and current dual-arm grasp-point poses & gripper states.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_demo_test_time",
                "description": "Load uniformly sampled visual keyframes from the current episode's official demonstration video (visual only, ephemeral).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_keyframes": {"type": "integer", "minimum": 2, "maximum": 8, "default": 5},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_episode",
                "description": "Cleanly end the current episode once all task requirements have been visually verified complete.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Brief summary of completed stages"},
                    },
                    "required": [],
                },
            },
        },
    ]
    if not enable_demo_tool:
        tools = [t for t in tools if t["function"]["name"] != "inspect_demo_test_time"]
    return tools


class BudgetExceededError(RuntimeError):
    """Raised when accumulated estimated VLM API spend exceeds `max_budget_usd`."""


@dataclass
class VLMUsageTracker:
    """Lightweight token & USD spend tracker (in-memory only)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_usd: float = 0.0

    def record(self, usage: Mapping[str, Any] | None, cfg: "VLMClientConfig") -> None:
        self.calls += 1
        if not usage:
            return
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.estimated_usd += (pt / 1_000_000.0) * cfg.input_usd_per_1m + (ct / 1_000_000.0) * cfg.output_usd_per_1m

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_usd": round(self.estimated_usd, 6),
        }


@dataclass(frozen=True)
class VLMClientConfig:
    api_base: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    model_name: str = "gemini-robotics-er-2-preview"
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 16384
    reasoning_effort: str | None = "medium"
    timeout_s: float = 120.0
    keep_last_image_turns: int = 1
    keep_recent_turns: int = 2
    input_usd_per_1m: float = 1.0
    output_usd_per_1m: float = 5.0
    max_budget_usd: float = 0.0


def _sanitize_for_json(obj: Any, _depth: int = 0) -> Any:
    """Recursively converts arbitrary Python/NumPy objects & non-string dict keys to JSON-safe values."""
    if _depth > 16:
        return str(obj)
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else str(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 64:
            return f"<ndarray shape={list(obj.shape)} dtype={obj.dtype}>"
        return _sanitize_for_json(obj.tolist(), _depth + 1)
    if isinstance(obj, np.generic):
        return _sanitize_for_json(obj.item(), _depth + 1)
    if isinstance(obj, dict):
        return {
            (k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): _sanitize_for_json(v, _depth + 1)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(v, _depth + 1) for v in obj]
    return str(obj)


def _safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """JSON serializer that safely handles numpy arrays/scalars, tuple dict keys, NaN/Inf, and arbitrary objects."""
    return json.dumps(_sanitize_for_json(obj), **kwargs)


def default_openai_chat_fn(
    cfg: VLMClientConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    usage_tracker: VLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Standard OpenAI-compatible chat/completions call with budget guard & 429/5xx retry."""
    if usage_tracker is not None and cfg.max_budget_usd > 0.0 and usage_tracker.estimated_usd >= cfg.max_budget_usd:
        raise BudgetExceededError(
            f"Estimated VLM spend (${usage_tracker.estimated_usd:.4f}) reached budget cap (${cfg.max_budget_usd:.4f})."
        )

    api_key = os.environ.get(cfg.api_key_env, "")
    payload: dict[str, Any] = {
        "model": cfg.model_name,
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if cfg.reasoning_effort:
        payload["reasoning_effort"] = cfg.reasoning_effort

    headers = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{cfg.api_base.rstrip('/')}/chat/completions"
    body = _safe_json_dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    max_attempts = 6
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if usage_tracker is not None:
                usage_tracker.record(data.get("usage"), cfg)
            return data["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            last_err = e
            retryable = e.code in (429, 500, 502, 503, 504)
            if retryable and attempt < max_attempts - 1:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else float(min(2 * (attempt + 1), 15))
                time.sleep(min(wait_s, 30.0))
                continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as e:
            last_err = e
            if attempt < max_attempts - 1:
                time.sleep(float(min(2 * (attempt + 1), 15)))
                continue
            raise
    raise last_err  # type: ignore[misc]


def make_vlm_point_fn(
    cfg: VLMClientConfig,
    usage_tracker: VLMUsageTracker | None = None,
) -> Callable[[np.ndarray, str], str]:
    """Creates a decoupled OpenAI-compatible 2D pointing callback for VisionToolkit."""
    def _point(img_rgb: np.ndarray, prompt_text: str) -> str:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": encode_rgb_jpeg_data_url(img_rgb)}},
                ],
            }
        ]
        msg = default_openai_chat_fn(cfg, msgs, tools=[], usage_tracker=usage_tracker)
        return str(msg.get("content") or "")
    return _point


class KeyposeAgentLoop:
    """Orchestrates System 2 VLM tool-calling with Modules 1-5 in a single episode."""

    def __init__(
        self,
        executor: KeyposeMotionExecutor,
        vision: VisionToolkit,
        demo_reader: EphemeralDemoReader,
        memory: EpisodeMemory | None = None,
        vlm_cfg: VLMClientConfig = VLMClientConfig(),
        chat_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]] | None = None,
        geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
        usage_tracker: VLMUsageTracker | None = None,
    ) -> None:
        self.executor = executor
        self.vision = vision
        self.demo_reader = demo_reader
        self.memory = memory or EpisodeMemory()
        self.vlm_cfg = vlm_cfg
        self.usage_tracker = usage_tracker or VLMUsageTracker()
        self.chat_fn = chat_fn or (
            lambda msgs, tools: default_openai_chat_fn(vlm_cfg, msgs, tools, usage_tracker=self.usage_tracker)
        )
        self.geom = geom
        self.servo = EyeInHandVisualServo(self.executor, self.vision, geom=self.geom)
        self.skills = ManipulationSkills(self.executor, self.vision, self.servo, geom=self.geom)
        self.sandbox = PythonCellSandbox(geom=self.geom)
        self.tools = build_tool_schemas(enable_demo_tool=self.demo_reader.is_available)
        self._messages: list[dict[str, Any]] = []
        self._instruction: str = ""
        self._initial_obs_content: list[dict[str, Any]] = []
        self._demo_image_blocks: list[dict[str, Any]] = []
        self._turn_records: list[dict[str, Any]] = []
        self._last_head_url: str | None = None
        self._turn_count: int = 0

    def reset(self) -> None:
        """Mandatory per-episode reset: wipes all ephemeral state, memory, and demo buffers."""
        self.executor.reset()
        self.skills.reset()
        self.vision.reset()
        self.sandbox.reset()
        self.demo_reader.reset()
        self.memory.reset()
        self._messages = []
        self._instruction = ""
        self._initial_obs_content = []
        self._demo_image_blocks = []
        self._turn_records = []
        self._last_head_url = None
        self._turn_count = 0

    def _format_state_summary(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        st = obs["state"]
        summary: dict[str, Any] = {}
        for arm in ARMS:
            f7 = np.asarray(st[f"{arm}_ee_pose"], dtype=np.float64).reshape(7)
            gp = flange_pose7_to_grasp_pose(f7, geom=self.geom)
            r_xyz = world_xyz_to_robot_xyz(gp.xyz(), geom=self.geom)
            g = float(np.asarray(st[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)[0])
            summary[arm] = {
                "grasp_pose_world": gp.as_dict(),
                "robot_xyz_m": [round(float(v), 4) for v in r_xyz],
                "gripper": round(g, 3),
            }
        return summary

    @staticmethod
    def _save_live_frame(img: np.ndarray) -> None:
        live_path = os.environ.get("KEYPOSE_LIVE_FRAME_PATH", "").strip()
        if not live_path:
            return
        try:
            from PIL import Image

            os.makedirs(os.path.dirname(live_path) or ".", exist_ok=True)
            tmp_path = live_path + ".tmp.png"
            Image.fromarray(np.asarray(img, dtype=np.uint8)).save(tmp_path)
            os.replace(tmp_path, live_path)
        except Exception:
            pass

    def _build_obs_content(
        self,
        obs: Mapping[str, Any],
        header_text: str,
        calibs: Mapping[str, CameraCalibration] | None = None,
    ) -> list[dict[str, Any]]:
        summary = self._format_state_summary(obs)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": header_text + "\n" + _safe_json_dumps(summary)}
        ]
        vision = obs.get("vision", {})
        calibs = calibs or {}
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cam in vision and "color" in vision[cam]:
                img = vision[cam]["color"]
                if cam == "cam_head" and cam in calibs:
                    l_w = np.array([summary["left"]["grasp_pose_world"][k] for k in ("x", "y", "z")])
                    r_w = np.array([summary["right"]["grasp_pose_world"][k] for k in ("x", "y", "z")])
                    img = render_axis_and_tcp_overlay_rgb(img, calibs[cam], left_tcp_w=l_w, right_tcp_w=r_w)
                data_url = encode_rgb_jpeg_data_url(img)
                if cam == "cam_head":
                    self._save_live_frame(img)
                    self._last_head_url = data_url
                content.append({"type": "text", "text": f"[{cam}]"})
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        return content

    @staticmethod
    def _strip_images_from_msg(msg: dict[str, Any]) -> dict[str, Any]:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            return msg
        text_only = [
            b for b in msg["content"]
            if b.get("type") == "text" and not str(b.get("text", "")).startswith("[")
        ]
        if not text_only:
            text_only = [{"type": "text", "text": "[earlier observation images omitted]"}]
        return {"role": "user", "content": text_only}

    def _compile_messages_for_api(
        self,
        obs: Mapping[str, Any],
        calibs: Mapping[str, CameraCalibration],
    ) -> list[dict[str, Any]]:
        """State-centric context compiler: Task Anchor + compressed history + recent turns + fresh visuals."""
        compiled: list[dict[str, Any]] = [{"role": "system", "content": FROZEN_SYSTEM_PROMPT}]

        if not self._turn_records:
            compiled.append({"role": "user", "content": self._initial_obs_content})
            return compiled

        keep_recent = max(1, int(self.vlm_cfg.keep_recent_turns))
        older = self._turn_records[:-keep_recent]
        recent = self._turn_records[-keep_recent:]

        # Determine the last turn that physically moved the scene so older locate_3d entries are marked stale.
        last_motion_turn = max((r["turn"] for r in self._turn_records if r.get("has_motion")), default=0)

        anchor_lines: list[str] = [f"Task Instruction:\n{self._instruction}"]
        if older:
            anchor_lines.append("\n## Compressed Earlier Turns")
            for rec in older:
                stale_tag = (
                    " [3D coords STALE after later motion]"
                    if rec.get("has_locate") and rec["turn"] < last_motion_turn
                    else ""
                )
                anchor_lines.append(f"- Turn {rec['turn']}: {rec['summary']}{stale_tag}")

        mem_snap = self.memory.snapshot()
        if mem_snap.get("plan") or mem_snap.get("kv") or mem_snap.get("events"):
            anchor_lines.append(f"\n## Working Memory\n{_safe_json_dumps(mem_snap, ensure_ascii=False)}")

        py_vars = self.sandbox.summarize_vars()
        if py_vars:
            anchor_lines.append(
                "\n## Persistent Python Cell Variables (still live in `run_python`)\n"
                + _safe_json_dumps(py_vars, ensure_ascii=False)
            )

        anchor_content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(anchor_lines)}]
        if self._demo_image_blocks:
            anchor_content.extend(self._demo_image_blocks)

        # If the latest turn executed motion, attach 1 pre-action cam_head frame for before/after visual diff.
        latest_rec = recent[-1]
        if latest_rec.get("has_motion") and latest_rec.get("pre_head_url"):
            anchor_content.append({"type": "text", "text": "[prev_cam_head before latest execute_keyposes]"})
            anchor_content.append({"type": "image_url", "image_url": {"url": latest_rec["pre_head_url"]}})

        # Check whether the latest recent turn already ends with fresh observation images.
        latest_has_images = any(
            m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(b.get("type") == "image_url" for b in m["content"])
            for m in latest_rec["messages"]
        )
        if not latest_has_images:
            # Ensure the VLM ALWAYS sees fresh current state + 3 camera views.
            anchor_content.extend(self._build_obs_content(obs, "\nCurrent state & observation:", calibs=calibs))

        compiled.append({"role": "user", "content": anchor_content})

        for r_idx, rec in enumerate(recent):
            is_latest = r_idx == len(recent) - 1
            for m in rec["messages"]:
                if is_latest:
                    compiled.append(m)
                else:
                    compiled.append(self._strip_images_from_msg(m))
        return compiled

    def _write_trace(self, record: dict[str, Any]) -> None:
        trace_path = os.environ.get("KEYPOSE_TRACE_LOG_PATH", "").strip()
        if not trace_path:
            return
        try:
            os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(_safe_json_dumps(record, ensure_ascii=False) + "\n")
                f.flush()
        except Exception:
            pass

    def _prune_old_images(self, msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        k = self.vlm_cfg.keep_last_image_turns
        img_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "user" and isinstance(m.get("content"), list)]
        keep = set(img_idxs[-k:])
        out: list[dict[str, Any]] = []
        for i, m in enumerate(msgs):
            if i in img_idxs and i not in keep:
                text_only = [b for b in m["content"] if b.get("type") == "text" and not str(b.get("text", "")).startswith("[")]
                if not text_only:
                    text_only = [{"type": "text", "text": "[earlier observation images omitted]"}]
                out.append({"role": "user", "content": text_only})
            else:
                out.append(m)
        return out

    def run_episode(
        self,
        initial_obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool],
        calibs: Mapping[str, CameraCalibration] | None = None,
        task_name_for_demo: str = "",
        max_agent_turns: int = 25,
    ) -> dict[str, Any]:
        """Runs a single isolated episode until `is_done_fn()` or `max_agent_turns`."""
        self.reset()
        obs = initial_obs
        extra = obs.get("extra_info") or {}
        # Combine dynamic per-episode instruction (e.g. obs["instruction"] / language_instruction)
        # with static detailed_instruction so per-episode goals are never shadowed.
        _inst_parts: list[str] = []
        for _k in ("instruction", "language_instruction", "prompt", "goal", "task_instruction"):
            _v = obs.get(_k)
            if isinstance(_v, str) and _v.strip() and _v.strip() not in _inst_parts:
                _inst_parts.append(_v.strip())
        for _k in ("instruction", "language_instruction", "prompt", "goal", "task_instruction", "detailed_instruction"):
            _v = extra.get(_k)
            if isinstance(_v, str) and _v.strip() and _v.strip() not in _inst_parts:
                _inst_parts.append(_v.strip())
        instruction = "\n\n".join(_inst_parts)
        self.sandbox.set_initial_obs(obs, instruction=instruction)
        explicit_calibs = calibs

        def _live_calibs(cur_obs: Mapping[str, Any]) -> Mapping[str, CameraCalibration]:
            if explicit_calibs is not None:
                return explicit_calibs
            return build_arx_x5_calibrations(cur_obs)  # type: ignore[arg-type]

        calibs_cur = _live_calibs(obs)

        # Only official instruction from obs["extra_info"]["detailed_instruction"] or obs["instruction"]
        self._instruction = instruction
        self._initial_obs_content = self._build_obs_content(
            obs, f"Task Instruction:\n{instruction}\n\nInitial state:", calibs=calibs_cur
        )
        self._messages = [
            {"role": "system", "content": FROZEN_SYSTEM_PROMPT},
            {"role": "user", "content": self._initial_obs_content},
        ]
        self._write_trace({
            "event": "sent_to_api_init",
            "instruction": instruction,
            "initial_state": self._format_state_summary(obs),
        })

        total_env_steps = 0
        tool_calls_executed = 0
        consecutive_api_errors = 0
        consecutive_no_tool_turns = 0
        finished_by_agent = False

        for turn in range(1, max_agent_turns + 1):
            if is_done_fn() or finished_by_agent:
                break
            self._turn_count = turn
            calibs_cur = _live_calibs(obs)
            compiled_msgs = self._compile_messages_for_api(obs, calibs_cur)
            t_vlm = time.time()
            try:
                assistant_msg = self.chat_fn(compiled_msgs, self.tools)
                consecutive_api_errors = 0
            except BudgetExceededError as e:
                print(
                    f"[KeyposeAgent] turn={turn}/{max_agent_turns} Budget cap reached: {e}",
                    flush=True,
                )
                self._write_trace({"event": "api_error", "turn": turn, "error": f"BudgetExceededError: {e}"})
                break
            except Exception as e:
                consecutive_api_errors += 1
                print(
                    f"[KeyposeAgent] turn={turn}/{max_agent_turns} VLM/network error ({consecutive_api_errors}/3): "
                    f"{type(e).__name__}: {e}",
                    flush=True,
                )
                self._write_trace({"event": "api_error", "turn": turn, "error": f"{type(e).__name__}: {e}"})
                if consecutive_api_errors >= 3:
                    break
                time.sleep(5.0)
                continue
            vlm_dt = time.time() - t_vlm
            self._messages.append(assistant_msg)
            turn_msgs: list[dict[str, Any]] = [assistant_msg]

            tool_calls = assistant_msg.get("tool_calls") or []
            tc_names = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
            print(
                f"[KeyposeAgent] turn={turn}/{max_agent_turns} vlm={vlm_dt:.2f}s "
                f"tools={tc_names} spend=${self.usage_tracker.estimated_usd:.4f}",
                flush=True,
            )
            self._write_trace({
                "event": "api_response",
                "turn": turn,
                "vlm_s": round(vlm_dt, 2),
                "spend_usd": round(self.usage_tracker.estimated_usd, 5),
                "content": assistant_msg.get("content"),
                "tool_calls": tool_calls,
            })
            if not tool_calls:
                consecutive_no_tool_turns += 1
                if consecutive_no_tool_turns >= 2 and total_env_steps > 0:
                    print(
                        f"[KeyposeAgent] turn={turn}/{max_agent_turns} Agent confirmed completion with no further tool calls; ending episode cleanly.",
                        flush=True,
                    )
                    finished_by_agent = True
                    break
                nudge_msg = {
                    "role": "user",
                    "content": (
                        "If the task is completely finished, call `finish_episode` to end the episode cleanly; "
                        "otherwise invoke a tool to execute the next step."
                    ),
                }
                self._messages.append(nudge_msg)
                turn_msgs.append(nudge_msg)
                self._turn_records.append({
                    "turn": turn,
                    "summary": "no tool call returned",
                    "has_motion": False,
                    "has_locate": False,
                    "pre_head_url": None,
                    "messages": turn_msgs,
                })
                continue
            consecutive_no_tool_turns = 0

            extra_images_for_next_user: list[dict[str, Any]] = []
            located_this_turn: list[dict[str, Any]] = []
            summary_parts: list[str] = []
            has_motion = False
            has_locate = False
            pre_head_url = self._last_head_url

            for tc in tool_calls:
                tc_id = tc.get("id", f"call_{turn}_{tool_calls_executed}")
                fn_name = tc.get("function", {}).get("name", "")
                raw_args = tc.get("function", {}).get("arguments", "{}")
                tool_calls_executed += 1
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except Exception as e:
                    args = {}
                    result_obj = {"ok": False, "error": f"Invalid JSON tool arguments: {e}"}
                    tmsg = {"role": "tool", "tool_call_id": tc_id, "content": _safe_json_dumps(result_obj)}
                    self._messages.append(tmsg)
                    turn_msgs.append(tmsg)
                    summary_parts.append(f"{fn_name}(invalid_json)")
                    self._write_trace({"event": "tool_result_sent_to_api", "turn": turn, "tool": fn_name, "args": {}, "result": result_obj})
                    continue

                try:
                    if fn_name == "observe":
                        calibs_cur = _live_calibs(obs)
                        result_obj = {"ok": True, "state": self._format_state_summary(obs)}
                        extra_images_for_next_user.extend(self._build_obs_content(obs, "Latest observation:", calibs=calibs_cur))
                        summary_parts.append("observe()")

                    elif fn_name == "crop_zoom":
                        view = args.get("view", "cam_head")
                        bbox = tuple(int(x) for x in args.get("bbox_norm_yx", [250, 250, 750, 750]))
                        img = obs.get("vision", {}).get(view, {}).get("color")
                        if img is not None:
                            crop = crop_zoom_rgb(img, bbox)  # type: ignore[arg-type]
                            result_obj = {"ok": True, "view": view, "bbox_norm_yx": list(bbox)}
                            extra_images_for_next_user.extend([
                                {"type": "text", "text": f"[crop_zoom {view} {list(bbox)}]"},
                                {"type": "image_url", "image_url": {"url": encode_rgb_jpeg_data_url(crop)}},
                            ])
                            summary_parts.append(f"crop_zoom({view})")
                        else:
                            result_obj = {"ok": False, "error": f"View {view!r} unavailable"}
                            summary_parts.append(f"crop_zoom({view}:failed)")

                    elif fn_name == "locate_3d":
                        has_locate = True
                        calibs_cur = _live_calibs(obs)
                        query = str(args.get("query", ""))
                        mode = str(args.get("mode", "plane"))
                        plane_z = float(args.get("plane_z_w", ARX_X5_TABLE_Z_W))
                        aux_req = str(args.get("aux_view", "auto"))
                        head_cam = obs.get("vision", {}).get("cam_head", {})
                        head_img = head_cam.get("color")
                        if head_img is None:
                            result_obj = {"ok": False, "error": "cam_head unavailable"}
                        elif mode == "two_views" and "cam_head" in calibs_cur:
                            candidates = (
                                [aux_req]
                                if aux_req in ("cam_left_wrist", "cam_right_wrist")
                                else ["cam_left_wrist", "cam_right_wrist"]
                            )
                            chosen = next(
                                (c for c in candidates if c in calibs_cur and obs.get("vision", {}).get(c, {}).get("color") is not None),
                                None,
                            )
                            if chosen is not None:
                                aux_img = obs["vision"][chosen]["color"]
                                loc = self.vision.locate_two_views(head_img, calibs_cur["cam_head"], aux_img, calibs_cur[chosen], query)
                                if not loc.ok:
                                    # Geometric outlier in two-view triangulation -> fall back to single-view mono-depth/plane
                                    fallback = self.vision.locate_on_plane(
                                        head_img, query, calib=calibs_cur.get("cam_head"), plane_z_w=plane_z
                                    )
                                    result_obj = fallback.as_dict()
                                    result_obj["note"] = f"two_views fallback ({loc.note})"
                                else:
                                    result_obj = loc.as_dict()
                            else:
                                loc = self.vision.locate_on_plane(
                                    head_img, query, calib=calibs_cur.get("cam_head"), plane_z_w=plane_z
                                )
                                result_obj = loc.as_dict()
                        else:
                            views_rgb = {
                                c: obs["vision"][c]["color"]
                                for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                                if c in obs.get("vision", {}) and obs["vision"][c].get("color") is not None
                            }
                            if self.vision.multiview_fn is not None and len(views_rgb) >= 1:
                                loc = self.vision.locate_3d_multiview(
                                    views_rgb, calibs_cur, query, plane_z_w=plane_z
                                )
                            else:
                                loc = self.vision.locate_on_plane(
                                    head_img, query, calib=calibs_cur.get("cam_head"), plane_z_w=plane_z
                                )
                            result_obj = loc.as_dict()

                        if result_obj.get("ok"):
                            located_this_turn.append({
                                "query": query,
                                "xyz_world": result_obj.get("xyz_world"),
                                "point_norm_yx": result_obj.get("point_norm_yx"),
                                "recommended_grasp_yaw_deg": result_obj.get("recommended_grasp_yaw_deg"),
                                "contact_left_w": result_obj.get("contact_left_w"),
                                "contact_right_w": result_obj.get("contact_right_w"),
                            })
                            xyz_s = result_obj.get("xyz_world")
                            summary_parts.append(
                                f"locate_3d({query[:20]}->{[round(v, 3) for v in xyz_s] if xyz_s else '?'})"
                            )
                        else:
                            summary_parts.append(f"locate_3d({query[:20]}:failed)")

                    elif fn_name == "inspect_demo_test_time":
                        max_kf = int(args.get("max_keyframes", 5))
                        result_obj = self.demo_reader.inspect_official_demo(task_name_for_demo, max_keyframes=max_kf)
                        demo_blocks: list[dict[str, Any]] = []
                        for kf in self.demo_reader.get_keyframes():
                            demo_blocks.extend([
                                {"type": "text", "text": f"[demo_keyframe progress={kf.progress_frac}]"},
                                {"type": "image_url", "image_url": {"url": encode_rgb_jpeg_data_url(kf.rgb)}},
                            ])
                        if demo_blocks:
                            self._demo_image_blocks = demo_blocks
                            extra_images_for_next_user.extend(demo_blocks)
                        summary_parts.append(f"inspect_demo({len(self.demo_reader.get_keyframes())}kf)")

                    elif fn_name == "pick_object":
                        has_motion = True
                        arm = str(args.get("arm", "left"))
                        target_q = str(args.get("target_query", ""))
                        yaw_arg = float(args["yaw_deg"]) if args.get("yaw_deg") is not None else None
                        z_off = float(args.get("grasp_z_offset_m", 0.0))
                        use_sv = bool(args.get("use_wrist_servo", True))
                        raw_axyz = args.get("approx_xyz")
                        axyz_arg = [float(v) for v in raw_axyz] if isinstance(raw_axyz, list) and len(raw_axyz) == 3 else None
                        result_obj, obs = self.skills.pick_object(
                            arm=arm,
                            target_query=target_q,
                            obs=obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=_live_calibs,
                            yaw_deg=yaw_arg,
                            grasp_z_offset_m=z_off,
                            use_wrist_servo=use_sv,
                            approx_xyz=axyz_arg,
                        )
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += int(result_obj.get("total_env_steps", 0))
                        summary_parts.append(
                            f"pick_object({arm}, {target_q[:20]} -> {result_obj.get('status')})"
                        )
                        extra_images_for_next_user.extend(
                            self._build_obs_content(
                                obs,
                                f"Post-pick observation (arm={arm}, target={target_q!r}, status={result_obj.get('status')}). "
                                "Inspect views and gripper_contact to verify grasp before proceeding:",
                                calibs=calibs_cur,
                            )
                        )

                    elif fn_name == "place_object":
                        has_motion = True
                        arm = str(args.get("arm", "left"))
                        target_q = str(args.get("target_query", ""))
                        z_off = float(args.get("z_offset_m", 0.01))
                        yaw_arg = float(args["yaw_deg"]) if args.get("yaw_deg") is not None else None
                        release_arg = bool(args.get("release", True))
                        use_sv = bool(args.get("use_wrist_servo", False))
                        raw_txyz = args.get("target_xyz")
                        txyz_arg = [float(v) for v in raw_txyz] if isinstance(raw_txyz, list) and len(raw_txyz) == 3 else None
                        result_obj, obs = self.skills.place_object(
                            arm=arm,
                            target_query=target_q,
                            obs=obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=_live_calibs,
                            z_offset_m=z_off,
                            yaw_deg=yaw_arg,
                            release=release_arg,
                            use_wrist_servo=use_sv,
                            target_xyz=txyz_arg,
                        )
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += int(result_obj.get("total_env_steps", 0))
                        summary_parts.append(
                            f"place_object({arm}, {target_q[:20]} -> {result_obj.get('status')})"
                        )
                        extra_images_for_next_user.extend(
                            self._build_obs_content(
                                obs,
                                f"Post-place observation (arm={arm}, target={target_q!r}, status={result_obj.get('status')}). "
                                "Inspect views to verify placement before proceeding:",
                                calibs=calibs_cur,
                            )
                        )

                    elif fn_name == "push_or_slide":
                        has_motion = True
                        arm = str(args.get("arm", "left"))
                        target_q = str(args.get("target_query", ""))
                        delta = [float(v) for v in (args.get("delta_xyz") or [0.0, 0.0, 0.0])]
                        closed_g = bool(args.get("closed_gripper", True))
                        result_obj, obs = self.skills.push_or_slide(
                            arm=arm,
                            target_query=target_q,
                            delta_xyz=delta,
                            obs=obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=_live_calibs,
                            closed_gripper=closed_g,
                        )
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += int(result_obj.get("total_env_steps", 0))
                        summary_parts.append(
                            f"push_or_slide({arm}, {target_q[:20]} -> {result_obj.get('status')})"
                        )
                        extra_images_for_next_user.extend(
                            self._build_obs_content(
                                obs,
                                f"Post-push observation (arm={arm}, target={target_q!r}, status={result_obj.get('status')}):",
                                calibs=calibs_cur,
                            )
                        )

                    elif fn_name == "execute_keyposes":
                        has_motion = True
                        raw_kps = args.get("keyposes", [])
                        steps = [
                            KeyposeStep(
                                left=kp.get("left"),
                                right=kp.get("right"),
                                left_gripper=kp.get("left_gripper"),
                                right_gripper=kp.get("right_gripper"),
                                mode=str(kp.get("mode", "joint")),
                                speed=str(kp.get("speed", "normal")),
                                gripper_dwell_steps=int(kp.get("gripper_dwell_steps", 6)),
                            )
                            for kp in raw_kps
                        ]
                        latest_obs_box = [obs]

                        def _tracked_step(a: dict[str, Any]) -> Mapping[str, Any]:
                            latest_obs_box[0] = step_fn(a)
                            return latest_obs_box[0]

                        rep: ExecutionReport = self.executor.execute_keyposes(
                            steps, obs, _tracked_step, is_done_fn=is_done_fn
                        )
                        obs = latest_obs_box[0]
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += rep.total_env_steps
                        result_obj = rep.as_dict()
                        ge_summary = (
                            " grasp_events="
                            + ",".join(
                                f"kp{e['keypose_idx']}:{e['arm']}:{e['action']}->{e['contact']}(g={e['measured']})"
                                for e in rep.grasp_events
                            )
                            if rep.grasp_events
                            else ""
                        )
                        summary_parts.append(
                            f"execute_keyposes({rep.completed_keyposes}/{rep.total_keyposes} {rep.status}{ge_summary})"
                        )
                        extra_images_for_next_user.extend(
                            self._build_obs_content(
                                obs,
                                f"Post-execution observation (status={rep.status}, completed={rep.completed_keyposes}/{rep.total_keyposes}). "
                                "Inspect wrist & head views, grasp_events, and gripper width to verify outcome before proceeding:",
                                calibs=calibs_cur,
                            )
                        )

                    elif fn_name == "run_python":
                        code_str = str(args.get("code", ""))
                        cell_res = self.sandbox.execute_cell(
                            code=code_str,
                            executor=self.executor,
                            vision=self.vision,
                            skills=self.skills,
                            memory=self.memory,
                            obs=obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=_live_calibs,
                        )
                        obs = cell_res.final_obs
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += cell_res.total_env_steps
                        if cell_res.had_motion:
                            has_motion = True
                        if cell_res.finished:
                            finished_by_agent = True
                        if cell_res.located_targets:
                            has_locate = True
                            located_this_turn.extend(cell_res.located_targets)
                        result_obj = cell_res.as_dict()
                        summary_parts.append(
                            f"run_python(ok={cell_res.ok}, motion={cell_res.had_motion}, steps={cell_res.total_env_steps})"
                        )
                        for snap_lbl, snap_img in cell_res.snapshots:
                            extra_images_for_next_user.extend([
                                {"type": "text", "text": f"[snapshot {snap_lbl}]"},
                                {"type": "image_url", "image_url": {"url": encode_rgb_jpeg_data_url(snap_img)}},
                            ])
                        if cell_res.had_motion:
                            extra_images_for_next_user.extend(
                                self._build_obs_content(
                                    obs,
                                    f"Post-Python-cell observation (ok={cell_res.ok}, steps={cell_res.total_env_steps}). "
                                    "Inspect views and stdout to verify outcome before proceeding:",
                                    calibs=calibs_cur,
                                )
                            )

                    elif fn_name == "active_measure":
                        has_motion = True
                        has_locate = True
                        arm = str(args.get("arm", "left"))
                        target_q = str(args.get("target_query", ""))
                        raw_ax = args.get("approx_xyz")
                        ax_arg = [float(v) for v in raw_ax] if isinstance(raw_ax, list) and len(raw_ax) == 3 else None
                        result_obj, obs = self.skills.active_measure(
                            arm=arm,
                            target_query=target_q,
                            obs=obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=_live_calibs,
                            approx_xyz=ax_arg,
                        )
                        calibs_cur = _live_calibs(obs)
                        total_env_steps += int(result_obj.get("total_env_steps", 0))
                        summary_parts.append(
                            f"active_measure({arm}, {target_q[:20]} -> {result_obj.get('status')})"
                        )
                        extra_images_for_next_user.extend(
                            self._build_obs_content(
                                obs,
                                f"Post-active_measure observation (arm={arm}, target={target_q!r}, status={result_obj.get('status')}):",
                                calibs=calibs_cur,
                            )
                        )

                    elif fn_name == "finish_episode":
                        finished_by_agent = True
                        summary_txt = str(args.get("summary") or "Task completed")
                        result_obj = {"ok": True, "finished": True, "summary": summary_txt}
                        summary_parts.append(f"finish_episode({summary_txt[:40]})")

                    elif fn_name == "episode_memory":
                        result_obj = self.memory.tool_dispatch(
                            str(args.get("op", "list")),
                            str(args.get("key", "")),
                            args.get("value"),
                        )
                        summary_parts.append(f"episode_memory({args.get('op', 'list')})")
                    else:
                        result_obj = {"ok": False, "error": f"Unknown tool: {fn_name!r}"}
                        summary_parts.append(f"unknown({fn_name})")
                except Exception as e:
                    result_obj = {"ok": False, "error": f"Tool {fn_name!r} failed: {type(e).__name__}: {e}"}
                    summary_parts.append(f"{fn_name}(error)")

                tmsg = {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": _safe_json_dumps(result_obj),
                }
                self._messages.append(tmsg)
                turn_msgs.append(tmsg)
                self._write_trace({
                    "event": "tool_result_sent_to_api",
                    "turn": turn,
                    "tool": fn_name,
                    "args": args,
                    "result": result_obj,
                })

            # MOKA-style visual feedback: render 1 annotated summary overlay for all locate_3d hits in this turn
            if located_this_turn and not has_motion and not is_done_fn():
                head_img = obs.get("vision", {}).get("cam_head", {}).get("color")
                if head_img is not None:
                    calibs_cur = _live_calibs(obs)
                    overlay = render_located_targets_overlay_rgb(head_img, calibs_cur.get("cam_head"), located_this_turn)
                    self._save_live_frame(overlay)
                    extra_images_for_next_user.extend([
                        {
                            "type": "text",
                            "text": (
                                f"[locate_3d_overlay: {len(located_this_turn)} targets & recommended grasp-jaw axes marked on cam_head — "
                                "visually verify alignment before executing keyposes]"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": encode_rgb_jpeg_data_url(overlay)}},
                    ])

            if extra_images_for_next_user and not is_done_fn():
                umsg = {"role": "user", "content": extra_images_for_next_user}
                self._messages.append(umsg)
                turn_msgs.append(umsg)

            self._turn_records.append({
                "turn": turn,
                "summary": "; ".join(summary_parts) if summary_parts else "done",
                "has_motion": has_motion,
                "has_locate": has_locate,
                "pre_head_url": pre_head_url if has_motion else None,
                "messages": turn_msgs,
            })

        return {
            "turns": self._turn_count,
            "tool_calls": tool_calls_executed,
            "total_env_steps": total_env_steps,
            "done": bool(is_done_fn()) or finished_by_agent,
            "finished_by_agent": finished_by_agent,
            "usage": self.usage_tracker.as_dict(),
        }
