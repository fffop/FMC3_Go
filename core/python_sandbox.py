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
    GraspPose,
    flange_pose7_to_grasp_pose,
    grasp_pose_to_flange_pose7,
    rotmat_to_quat,
    validate_grasp_pose,
    world_xyz_to_robot_xyz,
)
from core.skill_primitives import ManipulationSkills
from core.triangulation import triangulate_rays_world
from core.vision_tools import (
    ARX_X5_T_WRIST_CAM_IN_FLANGE,
    CameraCalibration,
    VisionToolkit,
    annotate_grid_rgb,
    build_arx_x5_calibrations,
    norm_yx_to_pixel_uv,
    parse_norm_point_json,
    pixel_to_world_ray,
    project_world_to_pixel,
    ray_plane_intersect_world,
)

_ALLOWED_IMPORTS = frozenset({"math", "json", "collections", "itertools", "statistics", "numpy", "time"})
_FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "open", "__import__",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint",
})
_MAX_STDOUT_CHARS = 4000
_MAX_MOTION_CALLS_PER_CELL = 80
_UNSET = object()


class _MemoryDict(dict):
    """Dict-compatible per-episode scratchpad that also supports `memory.kv[...]`."""

    @property
    def kv(self) -> "_MemoryDict":
        return self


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
        instruction: str = "",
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
        self._instruction = str(instruction or "")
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

    # ---- HexaShell 14 Orthogonal Atomic Tools (Motion 4, Perception 5, State 5) ----

    # [State 1/5] task()
    def task(self) -> str:
        """Returns the official task instruction string for the current episode."""
        return self._instruction

    # [State 2/5] state() — already defined below; [State 3/5] things()
    def things(self, name: str | None = None, value: Any = _UNSET) -> Any:
        """Ephemeral per-episode scene-memory registry (cleared on reset).

        - `robot.things()` -> dict of all stored static landmarks / objects.
        - `robot.things("red_block")` -> retrieve stored entry (or None).
        - `robot.things("red_block", val)` -> store/update entry.
        """
        if name is None:
            return dict(self._memory._kv)
        if value is _UNSET:
            return self._memory._kv.get(str(name))
        self._memory._kv[str(name)] = value
        return value

    # [State 4/5] image(view)
    def image(self, view: str = "cam_head") -> np.ndarray | None:
        """Returns a copy of the latest (H, W, 3) uint8 RGB image array for NumPy analysis."""
        img = self._obs.get("vision", {}).get(view, {}).get("color")
        return np.asarray(img, dtype=np.uint8).copy() if img is not None else None

    # [State 5/5] camera(view)
    def camera(self, view: str = "cam_head") -> dict[str, Any]:
        """Returns calibrated pinhole intrinsics `K` and live FK extrinsics `T_cam_to_world`."""
        calibs = self._calibs_fn(self._obs)
        if view not in calibs:
            raise ValueError(f"Camera {view!r} not calibrated (available: {list(calibs.keys())})")
        c = calibs[view]
        return {
            "view": view,
            "width": int(c.width),
            "height": int(c.height),
            "convention": c.convention,
            "K": c.K.copy(),
            "T_cam_to_world": c.T_cam_to_world.copy(),
        }

    # [Perception 1/5] look(view, label)
    def look(self, view: str = "all", label: str = "") -> dict[str, Any]:
        """Captures fresh camera frame(s) to be shown to the VLM after this cell finishes."""
        return self.snapshot(view=view, label=label)

    # [Perception 2/5] find(query, view)
    def find(self, query: str, view: str = "cam_head") -> dict[str, Any]:
        """Runs 2D VLM pointing (ER-2) + SAM 2.1 segmentation on `view`.

        Returns pixel center `(u, v)`, 2D bbox, mask area, and the boolean `(H, W)` `mask` array.
        """
        vision = self._obs.get("vision", {})
        img = vision.get(view, {}).get("color")
        if img is None:
            avail = [k for k, v in vision.items() if isinstance(v, Mapping) and v.get("color") is not None]
            msg = f"Camera {view!r} unavailable (available: {avail})"
            return {"ok": False, "query": query, "view": view, "error": msg, "note": msg}
        if self._vision.vlm_point_fn is None:
            msg = "vlm_point_fn unavailable"
            return {"ok": False, "query": query, "view": view, "error": msg, "note": msg}
        H, W = img.shape[:2]
        vis = annotate_grid_rgb(img)
        prompt = (
            f"Locate the center of '{query}' in this image. "
            'Return ONLY compact JSON: {"point": [y, x]} with integer coordinates in [0, 1000]. '
            'If not visible, return {"point": [-1, -1]}.'
        )
        pt = parse_norm_point_json(self._vision.vlm_point_fn(vis, prompt))
        if pt is None:
            msg = "target not visible"
            return {"ok": False, "query": query, "view": view, "error": msg, "note": msg}
        u, v = norm_yx_to_pixel_uv(pt, W, H)
        mask_arr: np.ndarray | None = None
        bbox_uv: list[float] | None = None
        area_px = 0
        if self._vision.segment_fn is not None:
            m = self._vision.segment_fn(img, u, v)
            if m is not None and m.shape == (H, W) and int(np.count_nonzero(m)) >= 10:
                mask_arr = np.asarray(m, dtype=bool)
                ys, xs = np.nonzero(mask_arr)
                u, v = float(np.median(xs)), float(np.median(ys))
                bbox_uv = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                area_px = int(xs.size)
        return {
            "ok": True,
            "query": query,
            "view": view,
            "point_uv": [round(u, 1), round(v, 1)],
            "bbox_uv": bbox_uv,
            "area_px": area_px,
            "mask": mask_arr,
        }

    # [Perception 3/5] measure(query, arm=None, plane_z_w=None)
    def measure(
        self,
        query: str,
        arm: str | None = None,
        plane_z_w: float | None = None,
        approx_xyz: Any = None,
    ) -> dict[str, Any]:
        """Measures 3D world pose, height, and 2D footprint of `query`.

        - If `arm` is omitted: single-view MoGe-2 / SAM 3D measurement (0 env steps).
        - If `arm` is 'left' or 'right': active calibrated head + wrist ray triangulation
          (millimeter accuracy, immune to monocular depth scale bias), preserving the same
          core geometry keys (`xyz_world`, `z_top_w`, `bbox_xy_w`, `extremes_xy_w`,
          `recommended_grasp_yaw_deg`, `minor_width_m`).
        """
        if arm is not None and arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r} (expected None, 'left', or 'right')")
        norm_approx: list[float] | None = None
        if approx_xyz is not None:
            arr = np.asarray(approx_xyz, dtype=np.float64).reshape(-1)
            if arr.size != 3:
                raise ValueError(f"approx_xyz must have 3 elements, got {arr.size}")
            norm_approx = [float(v) for v in arr]
        if arm in ARMS:
            res = self.active_measure(arm=arm, target_query=query, approx_xyz=norm_approx)
        else:
            res = self.locate(query=query, plane_z_w=plane_z_w)
            if res.get("ok"):
                # Ensure consistent core keys exist (None if unavailable)
                res.setdefault("z_top_w", res["xyz_world"][2] if res.get("xyz_world") else None)
                res.setdefault("bbox_xy_w", None)
                res.setdefault("extremes_xy_w", None)
                res.setdefault("recommended_grasp_yaw_deg", None)
                res.setdefault("minor_width_m", None)
            elif "error" not in res:
                res["error"] = res.get("note") or res.get("reason") or "measure failed"
        return res

    # [Perception 4/5] to_world(view, u, v, plane_z_w=None)
    def to_world(self, view: str, u: float, v: float, plane_z_w: float | None = None) -> dict[str, Any]:
        """Converts pixel `(u, v)` in `view` to a calibrated 3D world ray and plane intersection."""
        calibs = self._calibs_fn(self._obs)
        if view not in calibs:
            raise ValueError(f"Camera {view!r} not calibrated")
        o, d = pixel_to_world_ray(float(u), float(v), calibs[view])
        pz = self._geom.table_z_w if plane_z_w is None else float(plane_z_w)
        hit = ray_plane_intersect_world(float(u), float(v), calibs[view], plane_z_w=pz)
        return {
            "ray_origin": [round(float(x), 5) for x in o],
            "ray_dir": [round(float(x), 5) for x in d],
            "plane_xyz": [round(float(x), 4) for x in hit] if hit is not None else None,
        }

    # [Perception 5/5] to_pixel(view, xyz_w)
    def to_pixel(self, view: str, xyz_w: Any) -> list[float] | None:
        """Projects a 3D world point `[x, y, z]` into pixel coordinates `[u, v]` in `view`."""
        calibs = self._calibs_fn(self._obs)
        if view not in calibs:
            raise ValueError(f"Camera {view!r} not calibrated")
        uv = project_world_to_pixel(np.asarray(xyz_w, dtype=np.float64).reshape(3), calibs[view])
        return [round(float(uv[0]), 1), round(float(uv[1]), 1)] if uv is not None else None

    # [Motion 1/4] goto(arm, ..., dry_run=False, check=True)
    def goto(
        self,
        arm: str,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float | None = None,
        yaw_deg: float | None = None,
        gripper: float | None = None,
        mode: str = "auto",
        speed: str = "normal",
        dry_run: bool = False,
        check: bool = True,
    ) -> dict[str, Any]:
        """Moves `arm` TCP to target world grasp-point pose (or checks IK reachability when `dry_run=True`).

        When `check=True` (default) and `dry_run=False`, raises `RuntimeError` immediately if motion
        fails (`ik_failed`, `bounds_rejected`, `bimanual_collision_rejected`, `stalled`) so subsequent
        lines like `robot.gripper(arm, 1.0)` never execute after a failed move.
        """
        if arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r} (expected 'left' or 'right')")
        if mode not in ("auto", "joint", "cartesian"):
            raise ValueError(f"Invalid mode: {mode!r} (expected 'auto', 'joint', or 'cartesian')")
        if speed not in ("normal", "slow"):
            raise ValueError(f"Invalid speed: {speed!r} (expected 'normal' or 'slow')")
        if yaw_deg is not None:
            yaw_deg = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
        if gripper is not None:
            gripper = max(0.0, min(1.0, float(gripper)))
        if dry_run:
            cur = self.tcp_pose(arm)
            gp = GraspPose(
                x=cur["x"] if x is None else float(x),
                y=cur["y"] if y is None else float(y),
                z=cur["z"] if z is None else float(z),
                pitch_deg=cur["pitch_deg"] if pitch_deg is None else float(pitch_deg),
                roll_deg=cur["roll_deg"] if roll_deg is None else float(roll_deg),
                yaw_deg=cur["yaw_deg"] if yaw_deg is None else float(yaw_deg),
            )
            ok_b, msg_b = validate_grasp_pose(arm, gp, geom=self._geom)
            if not ok_b:
                return {"ok": False, "reachable": False, "status": "bounds_rejected", "reason": msg_b}
            cur_q = np.asarray(self._obs["state"][f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
            f7 = grasp_pose_to_flange_pose7(gp, geom=self._geom)
            sol = self._executor.planner.solve_ik(arm, cur_q, f7)
            return {
                "ok": sol is not None,
                "reachable": sol is not None,
                "status": "reachable" if sol is not None else "ik_failed",
                "reason": "ok" if sol is not None else "IK unreachable",
            }
        # Auto safe-transit (pre-approach): when mode="auto" commands a long horizontal move (>8cm)
        # directly into a low tabletop pose (<8cm above table), automatically transit overhead first
        # and descend vertically so the arm never sweeps diagonally through tabletop objects.
        if mode == "auto" and z is not None and (x is not None or y is not None):
            cur_p0 = self.tcp_pose(arm)
            tx0 = cur_p0["x"] if x is None else float(x)
            ty0 = cur_p0["y"] if y is None else float(y)
            tz0 = float(z)
            if math.hypot(tx0 - cur_p0["x"], ty0 - cur_p0["y"]) > self._geom.finger_length_m and tz0 < self._geom.table_z_w + self._geom.finger_length_m:
                z_obs_clear = self._geom.table_z_w + 0.12
                # Query cached MoGe-2 3D scene cloud along transit corridor to clear tall box walls/bottles/towers
                try:
                    mv_fn = getattr(self._vision, "multiview_fn", None)
                    mv_self = getattr(mv_fn, "__self__", None)
                    rec = getattr(mv_self, "_cache_val", None)
                    s_pts = getattr(rec, "scene_points_w", None) if rec is not None else None
                    if s_pts is not None and len(s_pts) > 0:
                        p0 = np.array([cur_p0["x"], cur_p0["y"]], dtype=np.float64)
                        p1 = np.array([tx0, ty0], dtype=np.float64)
                        seg = p1 - p0
                        seg_len = float(np.linalg.norm(seg))
                        if seg_len > 0.06:
                            u_seg = seg / seg_len
                            rel = s_pts[:, :2] - p0
                            proj = rel @ u_seg
                            perp = np.abs(rel[:, 0] * (-u_seg[1]) + rel[:, 1] * u_seg[0])
                            in_corr = (proj >= 0.04) & (proj <= seg_len - 0.04) & (perp <= 0.06)
                            if int(np.count_nonzero(in_corr)) >= 8:
                                # Ignore robot forearm points (>20cm above table); cap obstacle clearance at +20cm
                                obs_z = s_pts[in_corr, 2]
                                obs_z = obs_z[obs_z <= self._geom.table_z_w + 0.22]
                                if obs_z.size >= 8:
                                    z_hi = float(np.percentile(obs_z, 95))
                                    z_obs_clear = max(z_obs_clear, min(self._geom.table_z_w + 0.20, z_hi + 0.04))
                except Exception:
                    pass
                z_safe = min(self._geom.max_world_z_m, max(cur_p0["z"], tz0 + 0.10, z_obs_clear))
                rep_hi = self.goto(
                    arm=arm, x=tx0, y=ty0, z=z_safe,
                    pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg,
                    gripper=gripper, mode="auto", speed=speed, dry_run=False, check=check,
                )
                if not rep_hi.get("ok"):
                    return rep_hi
                return self.goto(
                    arm=arm, x=tx0, y=ty0, z=tz0,
                    pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg,
                    gripper=gripper, mode="cartesian", speed="slow", dry_run=False, check=check,
                )

        # Auto idle-arm retract: if the other arm is empty and physically obstructing the target XY,
        # smoothly tuck it back to home first to prevent bimanual interference & camera occlusion.
        other = "right" if arm == "left" else "left"
        if (
            other in self._home_joints
            and f"{other}_ee_pose" in self._obs.get("state", {})
            and not self.is_holding(other)
        ):
            cur_arm = self.tcp_pose(arm)
            tx = cur_arm["x"] if x is None else float(x)
            ty = cur_arm["y"] if y is None else float(y)
            cur_other = self.tcp_pose(other)
            if math.hypot(tx - cur_other["x"], ty - cur_other["y"]) < self._geom.bimanual_retract_clearance_m:
                # Only retract if other arm is not already near home
                cur_oq = np.asarray(self._obs["state"][f"{other}_arm_joint_state"], dtype=np.float64).reshape(-1)
                if float(np.max(np.abs(cur_oq - self._home_joints[other]))) > 0.15:
                    self.return_home(arm=other, open_grippers=True)

        eff_mode = "cartesian" if (mode == "auto" and self.is_holding(arm)) else ("joint" if mode == "auto" else mode)
        # Gentle initial lift-off when holding an object near the tabletop to prevent breaking static friction
        eff_speed = speed
        if speed == "normal" and self.is_holding(arm) and z is not None:
            cur_z_now = float(self.tcp_pose(arm)["z"])
            if cur_z_now < self._geom.table_z_w + self._geom.finger_length_m and float(z) > cur_z_now + 0.02:
                eff_speed = "slow"
        rep = self.move_to(
            arm=arm, x=x, y=y, z=z, pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg,
            gripper=gripper, mode=eff_mode, speed=eff_speed,
        )
        # Pure-kinematics IK resilience (100% task-agnostic):
        # 1. If auto-cartesian hit a mid-path 6-DoF singularity or wrist jump, fall back to joint-space planning.
        if rep.get("status") in ("ik_failed", "ik_jump") and mode == "auto" and eff_mode == "cartesian":
            rep = self.move_to(
                arm=arm, x=x, y=y, z=z, pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg,
                gripper=gripper, mode="joint", speed=speed,
            )
        # 2. If exact target pose is IK-unreachable at strict vertical pitch (e.g. far +Y reach or tall
        #    obstacle clearance), try gentle pitch relaxation (+10..+40 deg) at the EXACT (x, y, z) first,
        #    before falling back to slight Z lowering on elevated hover poses.
        if rep.get("status") == "ik_failed":
            cur_p = self.tcp_pose(arm)
            tx = cur_p["x"] if x is None else float(x)
            ty = cur_p["y"] if y is None else float(y)
            tz = cur_p["z"] if z is None else float(z)
            tp = cur_p["pitch_deg"] if pitch_deg is None else float(pitch_deg)
            tr = cur_p["roll_deg"] if roll_deg is None else float(roll_deg)
            tyaw = cur_p["yaw_deg"] if yaw_deg is None else float(yaw_deg)
            cur_q = np.asarray(self._obs["state"][f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
            yaw_cands = [tyaw, ((tyaw + 180.0 + 180.0) % 360.0) - 180.0] if not self.is_holding(arm) else [tyaw]

            found_alt: tuple[float, float, float] | None = None
            is_elevated = tz > self._geom.table_z_w + self._geom.finger_length_m
            # 2a. First try exact 180-deg parallel-jaw symmetry at the exact (x, y, z, pitch) when empty
            if len(yaw_cands) > 1:
                yc = yaw_cands[1]
                gp = GraspPose(x=tx, y=ty, z=tz, pitch_deg=tp, roll_deg=tr, yaw_deg=yc)
                ok_b, _ = validate_grasp_pose(arm, gp, geom=self._geom)
                if ok_b and self._executor.planner.solve_ik(arm, cur_q, grasp_pose_to_flange_pose7(gp, geom=self._geom)) is not None:
                    found_alt = (tz, tp, yc)
            # 2b. Only on elevated transit/hover poses (NEVER at tabletop grasp height, where joint-space
            #     pitch tilt sweeps sideways and flings objects!), try gentle +10/+20 deg pitch relaxation.
            if found_alt is None and is_elevated and abs(tp) <= 15.0:
                for dp in (10.0, 20.0):
                    pc = tp + dp
                    for yc in yaw_cands:
                        gp = GraspPose(x=tx, y=ty, z=tz, pitch_deg=pc, roll_deg=tr, yaw_deg=yc)
                        ok_b, _ = validate_grasp_pose(arm, gp, geom=self._geom)
                        if not ok_b:
                            continue
                        if self._executor.planner.solve_ik(arm, cur_q, grasp_pose_to_flange_pose7(gp, geom=self._geom)) is not None:
                            found_alt = (tz, pc, yc)
                            break
                    if found_alt is not None:
                        break
            # 2c. If still unreachable on an elevated hover pose, search 2-6cm lower Z
            if found_alt is None and is_elevated:
                z_floor = self._geom.table_z_w + 0.06
                for dz in (0.0, -0.02, -0.04, -0.06):
                    zc = max(z_floor, float(z) + dz)
                    for yc in yaw_cands:
                        if dz == 0.0 and yc == tyaw:
                            continue
                        gp = GraspPose(x=tx, y=ty, z=zc, pitch_deg=tp, roll_deg=tr, yaw_deg=yc)
                        ok_b, _ = validate_grasp_pose(arm, gp, geom=self._geom)
                        if not ok_b:
                            continue
                        if self._executor.planner.solve_ik(arm, cur_q, grasp_pose_to_flange_pose7(gp, geom=self._geom)) is not None:
                            found_alt = (zc, tp, yc)
                            break
                    if found_alt is not None:
                        break
            if found_alt is not None:
                zc, pc, yc = found_alt
                rep = self.move_to(
                    arm=arm, x=x, y=y, z=zc, pitch_deg=pc, roll_deg=roll_deg, yaw_deg=yc,
                    gripper=gripper, mode="joint", speed=speed,
                )
                if rep.get("status") == "reached":
                    print(f"[goto {arm}] IK-adjusted z={tz:.3f}->{zc:.3f}, pitch={tp:.0f}->{pc:.0f}, yaw={tyaw:.0f}->{yc:.0f}")
        ok_reached = rep.get("status") == "reached"
        rep["ok"] = ok_reached
        fe = rep.get("final_errors")
        if isinstance(fe, Mapping) and arm in fe:
            if not hasattr(self, "_last_arrival_err"):
                self._last_arrival_err = {}
            self._last_arrival_err[arm] = dict(fe[arm])
        if not ok_reached:
            status = rep.get("status", "unknown")
            reason = rep.get("reason", "")
            msg = (
                f"goto({arm}, x={x}, y={y}, z={z}) failed: status={status} ({reason}). "
                "Check reachability with dry_run=True, adjust z/yaw, or hand off to the other arm."
            )
            if check:
                raise RuntimeError(msg)
            print(f"[goto {arm} -> {status}] {reason}")
        return rep

    # [Motion 2/4] gripper(arm, width, dwell_steps=4, check=True)
    def gripper(self, arm: str, width: float, dwell_steps: int | None = None, check: bool = True) -> dict[str, Any]:
        """Sets gripper opening in [0.0 (closed), 1.0 (open)] and reports contact/holding status."""
        if arm not in ARMS:
            raise ValueError(f"Invalid arm: {arm!r} (expected 'left' or 'right')")
        w_clamped = max(0.0, min(1.0, float(width)))
        # Allow slightly longer PD clamping dwell (6 ticks) on close to build full static friction before lift
        eff_dwell = (6 if w_clamped < 0.25 else 4) if dwell_steps is None else int(dwell_steps)
        rep = self.set_gripper(arm=arm, width=w_clamped, dwell_steps=eff_dwell)
        status = str(rep.get("status", "unknown"))
        reason = str(rep.get("reason", ""))
        hard_fail = status not in ("reached", "grasp_missed")
        if hard_fail and check:
            raise RuntimeError(f"gripper({arm}, width={w_clamped}) failed: status={status} ({reason})")
        return {
            "ok": not hard_fail,
            "status": status,
            "width": round(self.gripper_width(arm), 3),
            "holding": self.is_holding(arm),
            "contact": (rep.get("gripper_contact") or {}).get(arm, "unknown"),
            "total_env_steps": rep.get("total_env_steps", 0),
            "reason": reason,
        }

    # [Motion 3/4] home(arm)
    def home(self, arm: str = "both", open_grippers: bool = True) -> dict[str, Any]:
        """Exact joint-space return to episode-start pose."""
        return self.return_home(arm=arm, open_grippers=open_grippers)

    # [Motion 4/4] wait(steps)
    def wait(self, steps: int = 5) -> dict[str, Any]:
        """Holds current joint pose for `steps` simulation ticks so physical contacts settle."""
        self._guard_motion_budget()
        self._had_motion = True
        st = self._obs.get("state", {})
        if "left_arm_joint_state" not in st or "right_arm_joint_state" not in st:
            return {"ok": False, "total_env_steps": 0}
        lq = np.asarray(st["left_arm_joint_state"], dtype=np.float64).reshape(-1)
        rq = np.asarray(st["right_arm_joint_state"], dtype=np.float64).reshape(-1)
        lg = self.gripper_width("left")
        rg = self.gripper_width("right")
        n = max(1, min(30, int(steps)))
        taken = 0
        for _ in range(n):
            if self._is_done_fn():
                break
            self._tracked_step(_make_joint_action(lq, rq, lg, rg))
            taken += 1
        self._total_env_steps += taken
        return {"ok": True, "total_env_steps": taken}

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
        last_err = getattr(self, "_last_arrival_err", {})
        out: dict[str, Any] = {
            "done": self.is_done(),
            "env_steps_used": int(self._total_env_steps),
            "table_z_w": self._geom.table_z_w,
            "workspace_x_bounds": list(self._geom.workspace_x_bounds),
            "workspace_y_bounds": list(self._geom.workspace_y_bounds),
            "workspace_z_bounds": list(self._geom.workspace_z_bounds),
        }
        if last_err:
            out["last_arrival_err"] = {k: dict(v) for k, v in last_err.items()}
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

    def triangulate(self, rays: list[Any], min_parallax_deg: float = 3.0) -> dict[str, Any]:
        np_rays: list[tuple[np.ndarray, np.ndarray]] = []
        for item in rays:
            if isinstance(item, Mapping):
                o, d = item["ray_origin"], item["ray_dir"]
            else:
                o, d = item
            np_rays.append((np.asarray(o, dtype=np.float64).reshape(3), np.asarray(d, dtype=np.float64).reshape(3)))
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
        if not captured:
            avail = [k for k, v in vision.items() if isinstance(v, Mapping) and v.get("color") is not None]
            return {"ok": False, "captured": [], "error": f"View {view!r} unavailable (available: ['all'] + {avail})"}
        return {"ok": True, "captured": captured}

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

    def grasp_proposals(
        self,
        query: str,
        arm: str | None = None,
        max_k: int = 5,
    ) -> dict[str, Any]:
        """Returns IK-filtered 6-DoF physical grasp proposals (topdown, waist, side, rim, thin) from MoGe-2 + SAM 2.1."""
        meas = self.measure(query)
        if not meas.get("ok"):
            return {"ok": False, "query": query, "proposals": [], "error": meas.get("error", "measure_failed")}
        from core.grasp_synthesizer import GripperGeometry, synthesize_grasp_proposals

        calibs = self._calibs_fn(self._obs)
        vis = self._obs.get("vision") or {}
        views = {
            k: np.asarray(v["color"], dtype=np.uint8)
            for k, v in vis.items()
            if isinstance(v, Mapping) and v.get("color") is not None
        }
        head_rgb = views.get("cam_head")
        head_calib = calibs.get("cam_head")
        mv_fn = getattr(self._vision, "multiview_fn", None)
        mv_self = getattr(mv_fn, "__self__", None)
        rec = getattr(mv_self, "_cache_val", None)
        if rec is None and callable(mv_fn) and head_rgb is not None and head_calib is not None:
            rec = mv_fn(views, calibs)
        if rec is None or "cam_head" not in rec.point_maps_w:
            return {"ok": True, "query": query, "proposals": [], "measure": meas}

        pm = rec.point_maps_w["cam_head"]
        nm = rec.normal_maps_w.get("cam_head")
        uv = meas.get("pixel_uv")
        seg_fn = getattr(self._vision, "segment_fn", None)
        obj_pts = None
        obj_nrms = None
        if callable(seg_fn) and head_rgb is not None and uv is not None:
            mask = seg_fn(head_rgb, float(uv[0]), float(uv[1]))
            if mask is not None and int(np.count_nonzero(mask)) >= 12:
                pts_m = pm[mask].astype(np.float64)
                fin = np.all(np.isfinite(pts_m), axis=1)
                if int(np.count_nonzero(fin)) >= 12:
                    obj_pts = pts_m[fin]
                    if nm is not None:
                        obj_nrms = nm[mask].astype(np.float64)[fin]
        if obj_pts is None:
            return {"ok": True, "query": query, "proposals": [], "measure": meas}

        raw_props = synthesize_grasp_proposals(
            obj_pts,
            scene_points_w=getattr(rec, "scene_points_w", None),
            cam_origin_w=head_calib.T_cam_to_world[:3, 3] if head_calib is not None else None,
            geom=GripperGeometry(table_z_w=self._geom.table_z_w),
            obj_normals_w=obj_nrms,
            max_k=max(8, int(max_k) * 2),
        )
        arms_to_check = (arm,) if arm in ARMS else ("left", "right")
        out_props: list[dict[str, Any]] = []
        for p in raw_props:
            for a in arms_to_check:
                gp = GraspPose(
                    x=float(p.xyz_world[0]),
                    y=float(p.xyz_world[1]),
                    z=float(p.xyz_world[2]),
                    pitch_deg=float(p.pitch_deg),
                    roll_deg=float(p.roll_deg),
                    yaw_deg=float(p.yaw_deg),
                )
                ok_b, _ = validate_grasp_pose(a, gp, geom=self._geom)
                if not ok_b:
                    continue
                cur_q = np.asarray(self._obs["state"][f"{a}_arm_joint_state"], dtype=np.float64).reshape(-1)
                if self._executor.planner.solve_ik(a, cur_q, grasp_pose_to_flange_pose7(gp, geom=self._geom)) is None:
                    continue
                out_props.append({
                    "arm": a,
                    "style": p.style,
                    "x": round(gp.x, 4),
                    "y": round(gp.y, 4),
                    "z": round(gp.z, 4),
                    "pitch_deg": round(gp.pitch_deg, 1),
                    "roll_deg": round(gp.roll_deg, 1),
                    "yaw_deg": round(gp.yaw_deg, 1),
                    "jaw_width_m": round(float(p.jaw_width_m), 4),
                    "score": round(float(p.score), 3),
                    "pre_xyz": [round(float(v), 4) for v in p.pre_xyz_world],
                })
                if len(out_props) >= int(max_k):
                    break
            if len(out_props) >= int(max_k):
                break
        return {"ok": True, "query": query, "proposals": out_props, "measure": meas}

    def look_at(
        self,
        arm: str,
        x: float,
        y: float,
        z: float | None = None,
        height: float = 0.14,
        mode: str = "overhead",
    ) -> dict[str, Any]:
        """Positions `arm`'s wrist camera to observe `(x, y, z)`.

        - `mode="overhead"` (default): hovers vertically above `(x, y, z + height)` at `pitch_deg=0`.
        - `mode="spotter"` (Active Bimanual Vision): positions the idle arm on its own side at an
          unobstructed oblique standoff (`~0.24–0.32m`) and aims its wrist-camera optical axis
          directly at `(x, y, z)` via exact `ARX_X5_T_WRIST_CAM_IN_FLANGE` inversion + `solve_ik`.
        """
        base_z = self._geom.table_z_w if z is None else float(z)
        if str(mode).lower() == "spotter":
            p_tgt = np.array([float(x), float(y), base_z], dtype=np.float64)
            side = -1.0 if arm == "left" else 1.0
            other = "right" if arm == "left" else "left"
            other_xyz = np.array(
                [self.tcp_pose(other)["x"], self.tcp_pose(other)["y"], self.tcp_pose(other)["z"]],
                dtype=np.float64,
            ) if f"{other}_ee_pose" in (self._obs.get("state") or {}) else None
            cur_q = np.asarray(self._obs["state"][f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
            T_cam_in_flange_inv = np.linalg.inv(ARX_X5_T_WRIST_CAM_IN_FLANGE)
            up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            # Search collision-free oblique camera vantages on the idle arm's side (pure geometry, zero hardcoding)
            for standoff, elev, y_off in (
                (0.24, 0.18, -0.06),
                (0.28, 0.20, -0.08),
                (0.22, 0.16, 0.00),
                (0.30, 0.22, -0.10),
                (0.26, 0.14, -0.12),
            ):
                p_cam = p_tgt + np.array([side * standoff, y_off, elev], dtype=np.float64)
                z_axis = p_cam - p_tgt  # USD camera looks along -Z
                zn = float(np.linalg.norm(z_axis))
                if zn < 1e-4:
                    continue
                z_axis /= zn
                x_axis = np.cross(up_w, z_axis)
                xn = float(np.linalg.norm(x_axis))
                if xn < 1e-4:
                    continue
                x_axis /= xn
                y_axis = np.cross(z_axis, x_axis)
                T_cam_w = np.eye(4, dtype=np.float64)
                T_cam_w[:3, 0] = x_axis
                T_cam_w[:3, 1] = y_axis
                T_cam_w[:3, 2] = z_axis
                T_cam_w[:3, 3] = p_cam
                T_flange_w = T_cam_w @ T_cam_in_flange_inv
                f7 = np.concatenate([T_flange_w[:3, 3], rotmat_to_quat(T_flange_w[:3, :3])])
                gp = flange_pose7_to_grasp_pose(f7, geom=self._geom)
                if other_xyz is not None and float(np.linalg.norm(np.array(gp.xyz()) - other_xyz)) < 0.20:
                    continue
                ok_b, _ = validate_grasp_pose(arm, gp, geom=self._geom)
                if not ok_b:
                    continue
                if self._executor.planner.solve_ik(arm, cur_q, f7) is not None:
                    rep = self.move_to(
                        arm=arm,
                        x=gp.x, y=gp.y, z=gp.z,
                        pitch_deg=gp.pitch_deg, roll_deg=gp.roll_deg, yaw_deg=gp.yaw_deg,
                        mode="joint", speed="normal",
                    )
                    rep["mode"] = "spotter"
                    rep["view"] = f"cam_{arm}_wrist"
                    rep["target_xyz"] = [round(float(v), 4) for v in p_tgt]
                    rep["cam_xyz"] = [round(float(v), 4) for v in p_cam]
                    return rep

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
        self._instruction: str = ""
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
        self._instruction = ""

    def set_initial_obs(self, obs: Mapping[str, Any], instruction: str = "") -> None:
        """Records exact episode-start joint angles & instruction (cleared on `reset()`)."""
        st = obs.get("state") or {}
        self._home_joints = {
            a: np.asarray(st[f"{a}_arm_joint_state"], dtype=np.float64).reshape(-1).copy()
            for a in ARMS
            if f"{a}_arm_joint_state" in st
        }
        self._instruction = str(instruction or "")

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
                if isinstance(v, np.ndarray):
                    s = f"<ndarray shape={v.shape} dtype={v.dtype}>"
                elif isinstance(v, dict) and "xyz_world" in v:
                    s = json.dumps(
                        {fk: v[fk] for fk in ("ok", "xyz_world", "z_top_w", "bbox_xy_w", "extremes_xy_w", "recommended_grasp_yaw_deg") if fk in v},
                        ensure_ascii=False,
                    )
                elif isinstance(v, dict) and "mask" in v:
                    s = json.dumps({fk: v[fk] for fk in ("ok", "query", "view", "point_uv", "bbox_uv", "area_px") if fk in v}, ensure_ascii=False)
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
            instruction=self._instruction,
        )
        self._ns["robot"] = proxy
        # Keep sandbox `memory` dict synced with EpisodeMemory scratchpad (supports both memory[k] and memory.kv[k])
        if not isinstance(memory._kv, _MemoryDict):
            memory._kv = _MemoryDict(memory._kv)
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
