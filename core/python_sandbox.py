"""Sandboxed Per-Episode Python Cell Runtime (RUA Paradigm, 100% Task-Agnostic).

Allows the VLM agent to compose multi-step closed-loop routines (perception, geometric
calculations in NumPy, branching, retries, and dual-arm coordination) inside a single
turn via `run_python(code)`.

Security & RoboDojo Compliance:
  - AST-validated before execution (restricted imports, no dunder/meta escapes, no OS/file I/O).
  - Exposes ONLY the clean `robot` proxy (pure RGB perception, kinematics, closed-loop skills,
    and proprioceptive state) plus `np`, `math`, `json`, and `memory`.
  - Strict episode isolation: `reset()` completely destroys all cell variables & state.
"""
from __future__ import annotations

import ast
import collections
import io
import itertools
import json
import math
import statistics
import sys
import time
import traceback
import types
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from core.memory_tool import EpisodeMemory
from core.motion_executor import KeyposeMotionExecutor, KeyposeStep, _make_joint_action, _resample_joint_path
from core.pose_math import (
    ARMS,
    DEFAULT_GEOMETRY,
    EmbodimentGeometry,
    flange_pose7_to_grasp_pose,
    world_xyz_to_robot_xyz,
)
from core.skill_primitives import ManipulationSkills
from core.triangulation import triangulate_rays_world
from core.vision_tools import (
    CameraCalibration,
    VisionToolkit,
    build_arx_x5_calibrations,
    pixel_to_world_ray,
)

_ALLOWED_IMPORTS = frozenset({"math", "json", "collections", "itertools", "statistics", "numpy", "time"})
_FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "open", "__import__",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint",
})
_MAX_STDOUT_CHARS = 4000
_MAX_MOTION_CALLS_PER_CELL = 24


def _validate_ast(code: str) -> str | None:
    """Validates Python source AST against sandbox security rules. Returns error string or None."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return f"SyntaxError: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"Disallowed import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                return f"Disallowed import from: {node.module!r}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"Disallowed dunder attribute access: {node.attr!r}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return f"Disallowed dunder name: {node.id!r}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return f"Disallowed builtin call: {node.func.id!r}"
    return None


def _safe_import(name: str, globals_d: Any = None, locals_d: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import of {name!r} is not permitted in the robot sandbox")
    safe_time = types.SimpleNamespace(
        time=time.time,
        monotonic=time.monotonic,
        perf_counter=time.perf_counter,
        sleep=lambda _s: None,
    )
    mod_map = {
        "math": math,
        "json": json,
        "collections": collections,
        "itertools": itertools,
        "statistics": statistics,
        "numpy": np,
        "time": safe_time,
    }
    return mod_map[root]


_SAFE_BUILTINS: dict[str, Any] = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "TypeError": TypeError,
}


@dataclass
class CellExecutionResult:
    """Outcome of executing a single Python Cell inside the robot sandbox."""

    ok: bool
    stdout: str
    error: str | None
    total_env_steps: int
    had_motion: bool
    finished: bool = False
    finish_summary: str = ""
    snapshots: list[tuple[str, np.ndarray]] = field(default_factory=list)
    located_targets: list[dict[str, Any]] = field(default_factory=list)
    final_obs: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "stdout": self.stdout,
            "had_motion": self.had_motion,
            "total_env_steps": int(self.total_env_steps),
        }
        if self.finished:
            out["finished"] = True
            out["finish_summary"] = self.finish_summary
        if self.error is not None:
            out["error"] = self.error
        if self.snapshots:
            out["snapshots_captured"] = [lbl for lbl, _ in self.snapshots]
        return out


class RobotCellProxy:
    """Clean, task-agnostic robot API exposed as `robot` inside Python Cells."""

    def __init__(
        self,
        executor: KeyposeMotionExecutor,
        vision: VisionToolkit,
        skills: ManipulationSkills,
        memory: EpisodeMemory,
        geom: EmbodimentGeometry,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool],
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]],
        real_stdout: Any = None,
        home_joints: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self._executor = executor
        self._vision = vision
        self._skills = skills
        self._memory = memory
        self._geom = geom
        self._obs: Mapping[str, Any] = obs
        self._step_fn = step_fn
        self._is_done_fn = is_done_fn
        self._calibs_fn = calibs_fn
        self._real_stdout = real_stdout
        self._home_joints = dict(home_joints or {})
        self._total_env_steps = 0
        self._had_motion = False
        self._motion_calls = 0
        self._finished = False
        self._finish_summary = ""
        self._snapshots: list[tuple[str, np.ndarray]] = []
        self._located_targets: list[dict[str, Any]] = []

    def _guard_motion_budget(self) -> None:
        if self._is_done_fn():
            raise RuntimeError("Episode already finished (is_done=True)")
        self._motion_calls += 1
        if self._motion_calls > _MAX_MOTION_CALLS_PER_CELL:
            raise RuntimeError(f"Exceeded max motion calls ({_MAX_MOTION_CALLS_PER_CELL}) in a single Python cell")

    def _tracked_step(self, action: dict[str, Any]) -> Mapping[str, Any]:
        # Temporarily restore real stdout so simulator step progress bars never pollute cell stdout
        if self._real_stdout is not None:
            saved = sys.stdout
            sys.stdout = self._real_stdout
            try:
                self._obs = self._step_fn(action)
            finally:
                sys.stdout = saved
        else:
            self._obs = self._step_fn(action)
        return self._obs

    # ---- State Primitives ----
    def is_done(self) -> bool:
        return bool(self._is_done_fn()) or self._finished

    def finish(self, summary: str = "") -> dict[str, Any]:
        """Signals that all task requirements are verified complete and cleanly ends the episode."""
        self._finished = True
        self._finish_summary = str(summary or "Task completed")
        return {"ok": True, "finished": True, "summary": self._finish_summary}

    def workspace_bounds(self) -> dict[str, Any]:
        return {
            "table_z_w": self._geom.table_z_w,
            "x_bounds": list(self._geom.workspace_x_bounds),
            "y_bounds": list(self._geom.workspace_y_bounds),
            "z_bounds": list(self._geom.workspace_z_bounds),
        }

    def gripper_width(self, arm: str) -> float:
        if arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r}")
        raw = self._obs.get("state", {}).get(f"{arm}_ee_joint_state")
        if raw is None:
            return 0.0
        val = float(np.asarray(raw, dtype=np.float64).reshape(-1)[0])
        return float(np.clip(val, 0.0, 1.0))

    def is_holding(self, arm: str) -> bool:
        g = self.gripper_width(arm)
        cfg = self._executor.cfg
        cmd = float(self._executor._last_gripper_cmd.get(arm, 1.0))
        return cmd <= cfg.gripper_closed_cmd_thresh and g > cfg.gripper_empty_meas_thresh

    def tcp_pose(self, arm: str) -> dict[str, float]:
        if arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r}")
        f7 = np.asarray(self._obs["state"][f"{arm}_ee_pose"], dtype=np.float64).reshape(7)
        gp = flange_pose7_to_grasp_pose(f7, geom=self._geom)
        return {
            "x": round(gp.x, 4),
            "y": round(gp.y, 4),
            "z": round(gp.z, 4),
            "pitch_deg": round(gp.pitch_deg, 1),
            "roll_deg": round(gp.roll_deg, 1),
            "yaw_deg": round(gp.yaw_deg, 1),
            "gripper": round(self.gripper_width(arm), 3),
        }

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"done": self.is_done()}
        for arm in ARMS:
            if f"{arm}_ee_pose" in self._obs.get("state", {}):
                p = self.tcp_pose(arm)
                rxyz = world_xyz_to_robot_xyz((p["x"], p["y"], p["z"]), geom=self._geom)
                p["robot_xyz"] = [round(v, 4) for v in rxyz]
                p["holding"] = self.is_holding(arm)
                out[arm] = p
        return out

    # ---- Perception & Triangulation Primitives ----
    def locate(self, query: str, mode: str = "plane", plane_z_w: float | None = None) -> dict[str, Any]:
        pz = self._geom.table_z_w if plane_z_w is None else float(plane_z_w)
        calibs = self._calibs_fn(self._obs)
        head_img = self._obs.get("vision", {}).get("cam_head", {}).get("color")
        if head_img is None:
            return {"ok": False, "error": "cam_head unavailable"}
        views_rgb = {
            c: self._obs["vision"][c]["color"]
            for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            if c in self._obs.get("vision", {}) and self._obs["vision"][c].get("color") is not None
        }
        if mode == "two_views" and "cam_head" in calibs:
            aux = next((c for c in ("cam_left_wrist", "cam_right_wrist") if c in calibs and c in views_rgb), None)
            if aux is not None:
                loc = self._vision.locate_two_views(head_img, calibs["cam_head"], views_rgb[aux], calibs[aux], query)
                if loc.ok:
                    d = loc.as_dict()
                    self._located_targets.append({"query": query, **d})
                    return d
        if self._vision.multiview_fn is not None and len(views_rgb) >= 1:
            loc = self._vision.locate_3d_multiview(views_rgb, calibs, query, plane_z_w=pz)
        else:
            loc = self._vision.locate_on_plane(head_img, query, calib=calibs.get("cam_head"), plane_z_w=pz)
        d = loc.as_dict()
        if d.get("ok"):
            self._located_targets.append({"query": query, **d})
        return d

    def pixel_ray(self, view: str, u: float, v: float) -> tuple[list[float], list[float]]:
        calibs = self._calibs_fn(self._obs)
        if view not in calibs:
            raise ValueError(f"Camera {view!r} not calibrated")
        o, d = pixel_to_world_ray(float(u), float(v), calibs[view])
        return ([float(x) for x in o], [float(x) for x in d])

    def triangulate(self, rays: list[tuple[Any, Any]], min_parallax_deg: float = 3.0) -> dict[str, Any]:
        np_rays = [
            (np.asarray(o, dtype=np.float64).reshape(3), np.asarray(d, dtype=np.float64).reshape(3))
            for o, d in rays
        ]
        return triangulate_rays_world(np_rays, min_parallax_deg=float(min_parallax_deg)).as_dict()

    def active_measure(
        self,
        arm: str,
        target_query: str,
        approx_xyz: list[float] | None = None,
    ) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
        res, self._obs = self._skills.active_measure(
            arm=arm,
            target_query=target_query,
            obs=self._obs,
            step_fn=self._tracked_step,
            is_done_fn=self._is_done_fn,
            calibs_fn=self._calibs_fn,
            approx_xyz=approx_xyz,
        )
        self._total_env_steps += int(res.get("total_env_steps", 0))
        return res

    def align_2d(
        self,
        source_query: str,
        target_query: str,
        plane_z_w: float | None = None,
        refresh_target: bool = False,
    ) -> dict[str, Any]:
        pz = self._geom.table_z_w if plane_z_w is None else float(plane_z_w)
        calibs = self._calibs_fn(self._obs)
        head_img = self._obs.get("vision", {}).get("cam_head", {}).get("color")
        head_calib = calibs.get("cam_head")
        if head_img is None or head_calib is None:
            return {"ok": False, "note": "cam_head unavailable"}
        return self._vision.align_2d(
            head_img, head_calib, source_query, target_query, plane_z_w=pz, reuse_cached_target=not refresh_target
        )

    def snapshot(self, view: str = "cam_head", label: str = "") -> dict[str, Any]:
        vision = self._obs.get("vision", {})
        targets = ("cam_head", "cam_left_wrist", "cam_right_wrist") if view == "all" else (view,)
        captured: list[str] = []
        for c in targets:
            img = vision.get(c, {}).get("color")
            if img is not None:
                tag = f"{label}:{c}" if label else c
                self._snapshots.append((tag, np.asarray(img, dtype=np.uint8).copy()))
                captured.append(tag)
        return {"ok": bool(captured), "captured": captured}

    # ---- Atomic Motion Primitives ----
    def move_to(
        self,
        arm: str,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float | None = None,
        yaw_deg: float | None = None,
        gripper: float | None = None,
        mode: str = "joint",
        speed: str = "normal",
        dwell_steps: int = 6,
    ) -> dict[str, Any]:
        if arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r}")
        self._guard_motion_budget()
        self._had_motion = True
        patch = {
            k: float(v)
            for k, v in (
                ("x", x), ("y", y), ("z", z),
                ("pitch_deg", pitch_deg), ("roll_deg", roll_deg), ("yaw_deg", yaw_deg),
            )
            if v is not None
        }
        kp = KeyposeStep(
            left=patch if (arm == "left" and patch) else None,
            right=patch if (arm == "right" and patch) else None,
            left_gripper=float(gripper) if (arm == "left" and gripper is not None) else None,
            right_gripper=float(gripper) if (arm == "right" and gripper is not None) else None,
            mode=str(mode),
            speed=str(speed),
            gripper_dwell_steps=int(dwell_steps),
        )
        rep = self._executor.execute_keyposes([kp], self._obs, self._tracked_step, is_done_fn=self._is_done_fn)
        self._total_env_steps += rep.total_env_steps
        return rep.as_dict()

    def set_gripper(self, arm: str, width: float, dwell_steps: int = 8) -> dict[str, Any]:
        return self.move_to(arm=arm, gripper=float(width), mode="cartesian", speed="slow", dwell_steps=dwell_steps)

    def return_home(self, arm: str = "both", open_grippers: bool = True) -> dict[str, Any]:
        """Smoothly returns the specified arm(s) in joint space to the exact episode-start pose."""
        if arm not in ("left", "right", "both"):
            raise ValueError(f"Invalid arm: {arm!r}")
        self._guard_motion_budget()
        self._had_motion = True
        targets = ("left", "right") if arm == "both" else (arm,)
        st = self._obs.get("state", {})
        cur_q = {
            a: np.asarray(st[f"{a}_arm_joint_state"], dtype=np.float64).reshape(-1)
            for a in ARMS
            if f"{a}_arm_joint_state" in st
        }
        goal_q = {
            a: (self._home_joints[a].copy() if (a in targets and a in self._home_joints) else cur_q[a].copy())
            for a in cur_q
        }
        if "left" not in cur_q or "right" not in cur_q:
            return {"ok": False, "status": "missing_joint_state", "total_env_steps": 0}

        max_step = float(self._executor.cfg.max_joint_step_normal_rad)
        trajs = {
            a: _resample_joint_path(np.vstack([cur_q[a], goal_q[a]]), max_step_rad=max_step, max_steps=120)
            for a in ARMS
        }
        n_sync = max(len(trajs["left"]), len(trajs["right"]))
        for a in ARMS:
            if len(trajs[a]) < n_sync:
                pad = np.repeat(trajs[a][-1:], n_sync - len(trajs[a]), axis=0)
                trajs[a] = np.vstack([trajs[a], pad])

        lg_start = self.gripper_width("left")
        rg_start = self.gripper_width("right")
        lg_goal = 1.0 if (open_grippers and "left" in targets) else lg_start
        rg_goal = 1.0 if (open_grippers and "right" in targets) else rg_start

        steps_taken = 0
        for i in range(n_sync):
            if self._is_done_fn():
                break
            frac = min(1.0, float(i + 1) / max(1.0, min(5.0, float(n_sync))))
            act = _make_joint_action(
                trajs["left"][i],
                trajs["right"][i],
                (1.0 - frac) * lg_start + frac * lg_goal,
                (1.0 - frac) * rg_start + frac * rg_goal,
            )
            self._tracked_step(act)
            steps_taken += 1

        for _ in range(4):
            if self._is_done_fn():
                break
            act = _make_joint_action(goal_q["left"], goal_q["right"], lg_goal, rg_goal)
            self._tracked_step(act)
            steps_taken += 1

        self._total_env_steps += steps_taken
        return {
            "ok": True,
            "status": "returned_home",
            "arm": arm,
            "total_env_steps": steps_taken,
        }

    def look_at(self, arm: str, x: float, y: float, z: float | None = None, height: float = 0.14) -> dict[str, Any]:
        base_z = self._geom.table_z_w if z is None else float(z)
        z_vantage, _ = self._skills._find_reachable_clearance_pose(
            arm, float(x), float(y), base_z + float(height), base_z + self._skills.cfg.min_hover_clearance_m, 0.0, self._obs
        )
        return self.move_to(
            arm=arm, x=float(x), y=float(y), z=z_vantage,
            pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, mode="joint", speed="normal",
        )

    def move_keyposes(self, keyposes: list[dict[str, Any]]) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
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
            for kp in keyposes
        ]
        rep = self._executor.execute_keyposes(steps, self._obs, self._tracked_step, is_done_fn=self._is_done_fn)
        self._total_env_steps += rep.total_env_steps
        return rep.as_dict()

    # ---- High-Level Closed-Loop Manipulation Skills ----
    def pick(
        self,
        arm: str,
        target_query: str,
        approx_xyz: list[float] | None = None,
        yaw_deg: float | None = None,
        grasp_z_offset_m: float = 0.0,
        use_wrist_servo: bool = True,
    ) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
        res, self._obs = self._skills.pick_object(
            arm=arm,
            target_query=target_query,
            obs=self._obs,
            step_fn=self._tracked_step,
            is_done_fn=self._is_done_fn,
            calibs_fn=self._calibs_fn,
            yaw_deg=yaw_deg,
            grasp_z_offset_m=float(grasp_z_offset_m),
            use_wrist_servo=bool(use_wrist_servo),
            approx_xyz=approx_xyz,
        )
        self._total_env_steps += int(res.get("total_env_steps", 0))
        return res

    def place(
        self,
        arm: str,
        target_query: str,
        target_xyz: list[float] | None = None,
        z_offset_m: float = 0.01,
        yaw_deg: float | None = None,
        release: bool = True,
        use_wrist_servo: bool = False,
    ) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
        res, self._obs = self._skills.place_object(
            arm=arm,
            target_query=target_query,
            obs=self._obs,
            step_fn=self._tracked_step,
            is_done_fn=self._is_done_fn,
            calibs_fn=self._calibs_fn,
            z_offset_m=float(z_offset_m),
            yaw_deg=yaw_deg,
            release=bool(release),
            use_wrist_servo=bool(use_wrist_servo),
            target_xyz=target_xyz,
        )
        self._total_env_steps += int(res.get("total_env_steps", 0))
        return res

    def push(
        self,
        arm: str,
        target_query: str,
        delta_xyz: list[float],
        closed_gripper: bool = True,
    ) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
        res, self._obs = self._skills.push_or_slide(
            arm=arm,
            target_query=target_query,
            delta_xyz=delta_xyz,
            obs=self._obs,
            step_fn=self._tracked_step,
            is_done_fn=self._is_done_fn,
            calibs_fn=self._calibs_fn,
            closed_gripper=bool(closed_gripper),
        )
        self._total_env_steps += int(res.get("total_env_steps", 0))
        return res

    def rotate_in_plane(
        self,
        arm: str,
        target_query: str,
        dtheta_deg: float,
        lift_m: float = 0.0,
        approx_xyz: list[float] | None = None,
        use_wrist_servo: bool = True,
    ) -> dict[str, Any]:
        self._guard_motion_budget()
        self._had_motion = True
        res, self._obs = self._skills.rotate_in_plane(
            arm=arm,
            target_query=target_query,
            dtheta_deg=float(dtheta_deg),
            obs=self._obs,
            step_fn=self._tracked_step,
            is_done_fn=self._is_done_fn,
            calibs_fn=self._calibs_fn,
            lift_m=float(lift_m),
            approx_xyz=approx_xyz,
            use_wrist_servo=bool(use_wrist_servo),
        )
        self._total_env_steps += int(res.get("total_env_steps", 0))
        return res


class PythonCellSandbox:
    """Persistent per-episode Python Cell interpreter (completely wiped on `reset()`)."""

    def __init__(self, geom: EmbodimentGeometry = DEFAULT_GEOMETRY) -> None:
        self.geom = geom
        self._ns: dict[str, Any] = {}
        self._home_joints: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self._ns = {
            "__builtins__": _SAFE_BUILTINS,
            "np": np,
            "math": math,
            "json": json,
            "memory": {},
        }
        self._home_joints = {}

    def set_initial_obs(self, obs: Mapping[str, Any]) -> None:
        """Records exact episode-start joint angles for `robot.return_home()` (cleared on `reset()`)."""
        st = obs.get("state") or {}
        self._home_joints = {
            a: np.asarray(st[f"{a}_arm_joint_state"], dtype=np.float64).reshape(-1).copy()
            for a in ARMS
            if f"{a}_arm_joint_state" in st
        }

    def summarize_vars(self, max_vars: int = 24, max_val_chars: int = 160) -> dict[str, str]:
        """Returns compact previews of user-defined Python cell variables for context continuity."""
        skip = {"__builtins__", "np", "math", "json", "memory", "robot"}
        out: dict[str, str] = {}
        for k, v in self._ns.items():
            if k in skip or k.startswith("_") or callable(v) or isinstance(v, (types.ModuleType, types.SimpleNamespace)):
                continue
            if len(out) >= max_vars:
                break
            try:
                if isinstance(v, dict) and "xyz_world" in v:
                    s = json.dumps(
                        {fk: v[fk] for fk in ("ok", "xyz_world", "z_top_w", "bbox_xy_w", "extremes_xy_w", "recommended_grasp_yaw_deg") if fk in v},
                        ensure_ascii=False,
                    )
                else:
                    s = repr(v)
            except Exception:
                s = f"<{type(v).__name__}>"
            if len(s) > max_val_chars:
                s = s[:max_val_chars] + "..."
            out[str(k)] = s
        return out

    def execute_cell(
        self,
        code: str,
        executor: KeyposeMotionExecutor,
        vision: VisionToolkit,
        skills: ManipulationSkills,
        memory: EpisodeMemory,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool],
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
    ) -> CellExecutionResult:
        err = _validate_ast(code)
        if err is not None:
            return CellExecutionResult(
                ok=False, stdout="", error=err, total_env_steps=0, had_motion=False, final_obs=obs
            )

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        real_stdout = sys.stdout
        proxy = RobotCellProxy(
            executor=executor,
            vision=vision,
            skills=skills,
            memory=memory,
            geom=self.geom,
            obs=obs,
            step_fn=step_fn,
            is_done_fn=is_done_fn,
            calibs_fn=get_calibs,
            real_stdout=real_stdout,
            home_joints=self._home_joints,
        )
        self._ns["robot"] = proxy
        # Keep sandbox `memory` dict synced with EpisodeMemory scratchpad
        self._ns["memory"] = memory._kv

        buf = io.StringIO()
        ok = True
        err_msg: str | None = None
        try:
            with redirect_stdout(buf):
                compiled = compile(code, "<robot_cell>", "exec")
                exec(compiled, self._ns, self._ns)  # noqa: S102 (AST-validated restricted sandbox)
        except Exception as e:
            ok = False
            tb = traceback.format_exc(limit=4)
            err_msg = f"{type(e).__name__}: {e}\n{tb.strip()}"

        stdout_text = buf.getvalue()
        if len(stdout_text) > _MAX_STDOUT_CHARS:
            stdout_text = stdout_text[:_MAX_STDOUT_CHARS] + "\n...[stdout truncated]"

        return CellExecutionResult(
            ok=ok,
            stdout=stdout_text,
            error=err_msg,
            total_env_steps=proxy._total_env_steps,
            had_motion=proxy._had_motion,
            finished=proxy._finished,
            finish_summary=proxy._finish_summary,
            snapshots=proxy._snapshots,
            located_targets=proxy._located_targets,
            final_obs=proxy._obs,
        )
