"""Module 2: Sparse Ordered Keypose Motion Executor (SOLVE-style, Joint-Space Output).

Task-agnostic execution engine converting sparse 6-DoF grasp-point keyposes into
smooth, bimanually synchronized `action_type: joint` trajectories for RoboDojo.

Implements 5 industry-standard practices:
  1. Dual-mode planning: `"joint"` (collision-free planner) vs `"cartesian"` (SE(3)
     straight-line + shortest-arc SLERP + continuous-seed IK).
  2. Smooth velocity profile: 5th-order minimum-jerk resampling bounded by per-step
     joint velocity limits (`normal` vs `slow`).
  3. Bimanual time-alignment: dual-arm segments synchronized to N = max(N_L, N_R).
  4. Gripper dwell: arm arrives first, then gripper actuates and holds for dwell steps.
  5. Online stall detection & structured execution report for closed-loop recovery.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from core.pose_math import (
    ARMS,
    DEFAULT_GEOMETRY,
    GRIPPER_BOUNDS,
    EmbodimentGeometry,
    GraspPose,
    check_bimanual_clearance,
    flange_pose7_to_grasp_pose,
    flange_pose7_to_tcp_pose7,
    grasp_pose_to_flange_pose7,
    interpolate_pose7,
    minimum_jerk_alpha,
    parse_partial_grasp_pose,
    pose_distance,
    rotate_flange_pose7_about_tool_axis,
    tcp_pose7_to_flange_pose7,
    validate_grasp_pose,
)


class PlannerBackend(Protocol):
    """Decoupled kinematics/planning backend (CuRobo in RoboDojo, Mock in offline tests)."""

    def plan_joint_path(
        self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray
    ) -> np.ndarray | None:
        """Returns (M, D) joint waypoints from current_joints to target_flange7, or None on failure."""
        ...

    def solve_ik(
        self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray
    ) -> np.ndarray | None:
        """Returns (D,) joint solution near current_joints for target_flange7, or None on failure."""
        ...


@dataclass(frozen=True)
class KeyposeStep:
    """One sparse keypose in an ordered sequence (partial pose fields hold current values)."""

    left: Mapping[str, float] | None = None
    right: Mapping[str, float] | None = None
    left_gripper: float | None = None
    right_gripper: float | None = None
    mode: str = "joint"  # "joint" | "cartesian"
    speed: str = "normal"  # "normal" | "slow"
    gripper_dwell_steps: int = 6


@dataclass
class ExecutionReport:
    """Structured physical feedback returned to System 2 after executing a keypose sequence."""

    status: str  # "reached" | "stalled" | "grasp_missed" | "ik_failed" | "bounds_rejected" | "bimanual_collision_rejected"
    completed_keyposes: int
    total_keyposes: int
    total_env_steps: int
    final_grasp_poses: dict[str, dict[str, float]] = field(default_factory=dict)
    final_grippers: dict[str, float] = field(default_factory=dict)
    gripper_contact: dict[str, str] = field(default_factory=dict)
    grasp_events: list[dict[str, Any]] = field(default_factory=list)
    final_errors: dict[str, dict[str, float]] = field(default_factory=dict)
    reason: str = "ok"

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "status": self.status,
            "completed_keyposes": self.completed_keyposes,
            "total_keyposes": self.total_keyposes,
            "total_env_steps": self.total_env_steps,
            "final_grasp_poses": self.final_grasp_poses,
            "final_grippers": self.final_grippers,
            "gripper_contact": self.gripper_contact,
            "final_errors": self.final_errors,
            "reason": self.reason,
        }
        if self.grasp_events:
            d["grasp_events"] = self.grasp_events
        return d


@dataclass(frozen=True)
class ExecutorConfig:
    """Universal motion-execution limits (embodiment-level, task-agnostic)."""

    control_hz: float = 25.0
    max_joint_step_normal_rad: float = 0.22
    max_joint_step_slow_rad: float = 0.08
    max_cartesian_step_m: float = 0.025
    max_cartesian_step_deg: float = 12.0
    max_ik_jump_rad: float = 0.85
    max_segment_steps: int = 150
    gripper_step_per_tick: float = 0.34
    # Parallel-jaw 180-deg tool-axis symmetry in free-space joint planning
    allow_gripper_symmetry: bool = True
    # Post-trajectory PD settling steps holding final commanded joint target
    max_settle_steps: int = 3
    # Online stall detection thresholds
    stall_window_steps: int = 6
    stall_progress_m: float = 0.0015
    stall_progress_deg: float = 0.5
    stall_joint_progress_rad: float = 0.005
    # Abort remaining transport/release steps when a close->open batch closes empty
    abort_on_empty_grasp: bool = True
    # Proprioceptive gripper contact classification thresholds (normalized [0, 1])
    gripper_closed_cmd_thresh: float = 0.15
    gripper_empty_meas_thresh: float = 0.012
    reached_pos_tol_m: float = 0.008
    reached_ang_tol_deg: float = 3.0


def _resample_joint_path(
    path: np.ndarray, max_step_rad: float, max_steps: int, smooth: bool = True
) -> np.ndarray:
    """Resamples an (M, D) joint path by arc-length with optional minimum-jerk time scaling."""
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if len(arr) <= 1:
        return arr

    diffs = np.diff(arr, axis=0)
    seg_max = np.max(np.abs(diffs), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_max)])
    total = float(cum[-1])
    if total < 1e-6:
        return arr[-1:, :]

    n_steps = int(math.ceil(total / max(max_step_rad, 1e-4)))
    n_steps = max(1, min(n_steps, max_steps))

    out = np.empty((n_steps, arr.shape[1]), dtype=np.float64)
    for i in range(n_steps):
        u = (i + 1) / n_steps
        s = (minimum_jerk_alpha(u) if smooth else u) * total
        idx = int(np.searchsorted(cum, s, side="right")) - 1
        idx = max(0, min(idx, len(arr) - 2))
        span = cum[idx + 1] - cum[idx]
        frac = 0.0 if span < 1e-12 else (s - cum[idx]) / span
        out[i] = (1.0 - frac) * arr[idx] + frac * arr[idx + 1]
    out[-1] = arr[-1]
    return out


def _pad_or_resample_to_len(traj: np.ndarray, target_len: int) -> np.ndarray:
    """Time-aligns a (K, D) joint trajectory to exact length `target_len`."""
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if len(arr) == target_len:
        return arr
    if len(arr) == 1:
        return np.repeat(arr, target_len, axis=0)
    src_t = np.linspace(0.0, 1.0, len(arr))
    dst_t = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, arr.shape[1]), dtype=np.float64)
    for d in range(arr.shape[1]):
        out[:, d] = np.interp(dst_t, src_t, arr[:, d])
    out[-1] = arr[-1]
    return out


def _read_obs_state(
    obs: Mapping[str, Any], geom: EmbodimentGeometry
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, GraspPose], dict[str, float]]:
    state = obs["state"]
    joints: dict[str, np.ndarray] = {}
    flanges: dict[str, np.ndarray] = {}
    grasps: dict[str, GraspPose] = {}
    grippers: dict[str, float] = {}
    for arm in ARMS:
        joints[arm] = np.asarray(state[f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
        flanges[arm] = np.asarray(state[f"{arm}_ee_pose"], dtype=np.float64).reshape(7)
        grasps[arm] = flange_pose7_to_grasp_pose(flanges[arm], geom=geom)
        g_raw = np.asarray(state[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)
        grippers[arm] = float(np.clip(g_raw[0], GRIPPER_BOUNDS[0], GRIPPER_BOUNDS[1]))
    return joints, flanges, grasps, grippers


def _make_joint_action(
    left_q: np.ndarray, right_q: np.ndarray, left_g: float, right_g: float
) -> dict[str, Any]:
    return {
        "left_arm_joint_state": np.asarray(left_q, dtype=np.float32).tolist(),
        "right_arm_joint_state": np.asarray(right_q, dtype=np.float32).tolist(),
        "left_ee_joint_state": [float(np.clip(left_g, GRIPPER_BOUNDS[0], GRIPPER_BOUNDS[1]))],
        "right_ee_joint_state": [float(np.clip(right_g, GRIPPER_BOUNDS[0], GRIPPER_BOUNDS[1]))],
    }


class KeyposeMotionExecutor:
    """Executes sparse ordered 6-DoF KeyposeStep lists via decoupled PlannerBackend."""

    def __init__(
        self,
        planner: PlannerBackend,
        geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
        cfg: ExecutorConfig = ExecutorConfig(),
    ) -> None:
        self.planner = planner
        self.geom = geom
        self.cfg = cfg
        self._last_gripper_cmd: dict[str, float] = {"left": 1.0, "right": 1.0}

    def reset(self) -> None:
        """Resets persistent commanded gripper state for a new episode."""
        self._last_gripper_cmd = {"left": 1.0, "right": 1.0}

    def _plan_single_arm_segment(
        self,
        arm: str,
        cur_q: np.ndarray,
        cur_flange7: np.ndarray,
        target_flange7: np.ndarray,
        mode: str,
        speed: str,
    ) -> tuple[np.ndarray | None, np.ndarray, str]:
        max_jstep = (
            self.cfg.max_joint_step_slow_rad
            if speed == "slow"
            else self.cfg.max_joint_step_normal_rad
        )
        if mode == "cartesian":
            # Interpolate in TCP (grasp-point) SE(3) frame so rotations pivot around
            # the fingertips rather than swinging on a 15 cm arc around the wrist flange.
            cur_tcp7 = flange_pose7_to_tcp_pose7(cur_flange7, geom=self.geom)
            target_tcp7 = flange_pose7_to_tcp_pose7(target_flange7, geom=self.geom)
            pos_d, ang_d = pose_distance(cur_tcp7, target_tcp7)
            step_m = self.cfg.max_cartesian_step_m * (0.6 if speed == "slow" else 1.0)
            step_deg = self.cfg.max_cartesian_step_deg * (0.6 if speed == "slow" else 1.0)
            n_cart = max(1, int(math.ceil(max(pos_d / step_m, ang_d / step_deg))))
            n_cart = min(n_cart, self.cfg.max_segment_steps)

            q_seed = cur_q.copy()
            waypoints: list[np.ndarray] = [q_seed]
            for i in range(1, n_cart + 1):
                tcp_i = interpolate_pose7(cur_tcp7, target_tcp7, i / n_cart, smooth=True)
                flange_i = tcp_pose7_to_flange_pose7(tcp_i, geom=self.geom)
                q_sol = self.planner.solve_ik(arm, q_seed, flange_i)
                if q_sol is None:
                    return None, target_flange7, f"cartesian IK failed at step {i}/{n_cart} for {arm} arm"
                q_sol = np.asarray(q_sol, dtype=np.float64).reshape(-1)
                if float(np.max(np.abs(q_sol - q_seed))) > self.cfg.max_ik_jump_rad:
                    return None, target_flange7, f"cartesian IK jump exceeded {self.cfg.max_ik_jump_rad} rad for {arm} arm"
                waypoints.append(q_sol)
                q_seed = q_sol
            resampled = _resample_joint_path(
                np.stack(waypoints, axis=0),
                max_step_rad=max_jstep,
                max_steps=self.cfg.max_segment_steps,
                smooth=False,  # Cartesian waypoints are already minimum-jerk timed
            )
            return resampled, target_flange7, "ok"

        # Default: joint-space collision-free planner with 180-deg parallel-jaw symmetry
        candidates = [target_flange7]
        if self.cfg.allow_gripper_symmetry:
            candidates.append(rotate_flange_pose7_about_tool_axis(target_flange7, 180.0))

        for cand_f7 in candidates:
            raw_path = self.planner.plan_joint_path(arm, cur_q, cand_f7)
            if raw_path is not None and len(raw_path) > 0:
                full_path = np.vstack([cur_q.reshape(1, -1), np.asarray(raw_path, dtype=np.float64)])
                resampled = _resample_joint_path(
                    full_path,
                    max_step_rad=max_jstep,
                    max_steps=self.cfg.max_segment_steps,
                    smooth=True,
                )
                return resampled, cand_f7, "ok"

        # Distinguish true IK unreachability from sampling-planner miss; if cspace planner exists, try it.
        ik_reachable = False
        plan_j2j = getattr(self.planner, "plan_joint_to_joint", None)
        for cand_f7 in candidates:
            q_goal = self.planner.solve_ik(arm, cur_q, cand_f7)
            if q_goal is None:
                continue
            ik_reachable = True
            if callable(plan_j2j):
                cspace_path = plan_j2j(arm, cur_q, np.asarray(q_goal, dtype=np.float64))
                if cspace_path is not None and len(cspace_path) > 0:
                    full_path = np.vstack([cur_q.reshape(1, -1), np.asarray(cspace_path, dtype=np.float64)])
                    resampled = _resample_joint_path(
                        full_path,
                        max_step_rad=max_jstep,
                        max_steps=self.cfg.max_segment_steps,
                        smooth=True,
                    )
                    return resampled, cand_f7, "ok"

        if not ik_reachable:
            return None, target_flange7, f"target pose IK-unreachable for {arm} arm"
        return None, target_flange7, f"joint planner returned no collision-free path for {arm} arm (IK reachable)"

    def execute_keyposes(
        self,
        keyposes: list[KeyposeStep],
        initial_obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
    ) -> ExecutionReport:
        """Executes an ordered sequence of KeyposeSteps online with stall detection & safety checks."""
        obs = initial_obs
        total_env_steps = 0
        completed = 0
        final_errors: dict[str, dict[str, float]] = {}
        grasp_events: list[dict[str, Any]] = []

        for kp_idx, kp in enumerate(keyposes):
            if is_done_fn is not None and is_done_fn():
                break

            cur_q, cur_f7, cur_gp, cur_g = _read_obs_state(obs, self.geom)
            target_gp: dict[str, GraspPose] = {}
            target_f7: dict[str, np.ndarray] = {}
            moving_arms: list[str] = []

            for arm, patch in (("left", kp.left), ("right", kp.right)):
                if patch is not None and len(patch) > 0:
                    gp = parse_partial_grasp_pose(cur_gp[arm], patch)
                    ok, msg = validate_grasp_pose(arm, gp, geom=self.geom)
                    if not ok:
                        return self._build_report(
                            "bounds_rejected", completed, len(keyposes), total_env_steps,
                            obs, final_errors, f"keypose[{kp_idx}] {arm}: {msg}", grasp_events=grasp_events
                        )
                    target_gp[arm] = gp
                    target_f7[arm] = grasp_pose_to_flange_pose7(gp, geom=self.geom)
                    moving_arms.append(arm)
                else:
                    target_gp[arm] = cur_gp[arm]
                    target_f7[arm] = cur_f7[arm]

            # Dual-arm TCP clearance check before moving
            safe_bi, bi_dist = check_bimanual_clearance(
                target_gp["left"], target_gp["right"], geom=self.geom
            )
            if not safe_bi:
                return self._build_report(
                    "bimanual_collision_rejected", completed, len(keyposes), total_env_steps,
                    obs, final_errors,
                    f"keypose[{kp_idx}] dual-arm TCP clearance {bi_dist:.3f}m below limit",
                    grasp_events=grasp_events,
                )

            # 1. Plan & execute arm trajectories (time-aligned if both arms move)
            hold_q: dict[str, np.ndarray] = {arm: cur_q[arm].copy() for arm in ARMS}
            if moving_arms:
                arm_trajs: dict[str, np.ndarray] = {}
                for arm in moving_arms:
                    # Orientation-preserving transit when holding an object: prefer TCP SE(3)
                    # cartesian straight-line motion so a held cup/bowl is never tilted or flipped
                    # by unconstrained joint-space wrist arcs; fall back to joint if cartesian IK fails.
                    seg_mode = kp.mode
                    if (
                        seg_mode == "joint"
                        and self._last_gripper_cmd[arm] <= self.cfg.gripper_closed_cmd_thresh
                        and cur_g[arm] >= self.cfg.gripper_empty_meas_thresh
                    ):
                        cart_traj, cart_f7, _ = self._plan_single_arm_segment(
                            arm, cur_q[arm], cur_f7[arm], target_f7[arm], "cartesian", kp.speed
                        )
                        if cart_traj is not None:
                            arm_trajs[arm] = cart_traj
                            target_f7[arm] = cart_f7
                            continue

                    traj, planned_f7, msg = self._plan_single_arm_segment(
                        arm, cur_q[arm], cur_f7[arm], target_f7[arm], seg_mode, kp.speed
                    )
                    if traj is None:
                        hint = ""
                        if abs(target_gp[arm].pitch_deg) > 45.0:
                            hint = (
                                f" (hint: target pitch_deg={target_gp[arm].pitch_deg:.1f} is near-horizontal; "
                                "use pitch_deg=0, roll_deg=0 for top-down tabletop grasping)"
                            )
                        return self._build_report(
                            "ik_failed", completed, len(keyposes), total_env_steps,
                            obs, final_errors, f"keypose[{kp_idx}] {msg}{hint}", grasp_events=grasp_events
                        )
                    arm_trajs[arm] = traj
                    target_f7[arm] = planned_f7

                n_sync = max(len(t) for t in arm_trajs.values())
                for arm in ARMS:
                    if arm in arm_trajs:
                        arm_trajs[arm] = _pad_or_resample_to_len(arm_trajs[arm], n_sync)
                    else:
                        arm_trajs[arm] = np.repeat(cur_q[arm].reshape(1, -1), n_sync, axis=0)
                    hold_q[arm] = arm_trajs[arm][-1].copy()

                # Persistent commanded gripper state: keep commanding `_last_gripper_cmd`
                # during arm transit so clamping force (e.g. 0.0) is NEVER lost even if
                # the VLM omits `left_gripper`/`right_gripper` (None) on a transport keypose.
                # Only open/close to a *new* explicit target after arriving at the keypose.
                transit_g = {
                    "left": self._last_gripper_cmd["left"],
                    "right": self._last_gripper_cmd["right"],
                }
                if kp.left_gripper is not None and cur_g["left"] < 0.90 and kp.left_gripper <= self._last_gripper_cmd["left"]:
                    transit_g["left"] = float(np.clip(kp.left_gripper, 0.0, 1.0))
                if kp.right_gripper is not None and cur_g["right"] < 0.90 and kp.right_gripper <= self._last_gripper_cmd["right"]:
                    transit_g["right"] = float(np.clip(kp.right_gripper, 0.0, 1.0))

                best_dist = {arm: (math.inf, math.inf) for arm in moving_arms}
                prev_q = {arm: cur_q[arm].copy() for arm in moving_arms}
                prev_gp = {arm: cur_gp[arm].xyz().copy() for arm in moving_arms}
                stall_cnt = {arm: 0 for arm in moving_arms}

                for t_i in range(n_sync):
                    if is_done_fn is not None and is_done_fn():
                        break
                    act = _make_joint_action(
                        arm_trajs["left"][t_i], arm_trajs["right"][t_i],
                        transit_g["left"], transit_g["right"],
                    )
                    obs = step_fn(act)
                    total_env_steps += 1

                    # Online stall detection (measured at the grasp point, mode-aware)
                    meas_q, meas_f7, meas_gp, _ = _read_obs_state(obs, self.geom)
                    for arm in moving_arms:
                        pe = float(np.linalg.norm(meas_gp[arm].xyz() - target_gp[arm].xyz()))
                        _, ae = pose_distance(meas_f7[arm], target_f7[arm])
                        bp, ba = best_dist[arm]
                        if pe <= self.cfg.reached_pos_tol_m and ae <= self.cfg.reached_ang_tol_deg:
                            stall_cnt[arm] = 0
                        elif kp.mode == "cartesian":
                            if pe < bp - self.cfg.stall_progress_m or ae < ba - self.cfg.stall_progress_deg:
                                stall_cnt[arm] = 0
                            else:
                                stall_cnt[arm] += 1
                        else:
                            # Joint-space paths may curve away from the goal temporarily;
                            # detect physical jam via lack of actual joint & TCP motion.
                            dq = float(np.max(np.abs(meas_q[arm] - prev_q[arm])))
                            dp = float(np.linalg.norm(meas_gp[arm].xyz() - prev_gp[arm]))
                            if dq >= self.cfg.stall_joint_progress_rad or dp >= self.cfg.stall_progress_m:
                                stall_cnt[arm] = 0
                            else:
                                stall_cnt[arm] += 1

                        if stall_cnt[arm] >= self.cfg.stall_window_steps:
                            final_errors[arm] = {"pos_err_m": round(pe, 4), "ang_err_deg": round(ae, 2)}
                            return self._build_report(
                                "stalled", completed, len(keyposes), total_env_steps,
                                obs, final_errors,
                                f"keypose[{kp_idx}] {arm} arm stalled ({stall_cnt[arm]} steps, err={pe*1000:.1f}mm)",
                                grasp_events=grasp_events,
                            )
                        best_dist[arm] = (min(bp, pe), min(ba, ae))
                        prev_q[arm] = meas_q[arm].copy()
                        prev_gp[arm] = meas_gp[arm].xyz().copy()

                # Post-trajectory PD settling: hold commanded terminal joint target briefly
                # until tracking lag converges within tolerance (or error stops decreasing).
                for _ in range(max(0, int(self.cfg.max_settle_steps))):
                    if is_done_fn is not None and is_done_fn():
                        break
                    _, meas_f7, meas_gp, _ = _read_obs_state(obs, self.geom)
                    if all(
                        float(np.linalg.norm(meas_gp[arm].xyz() - target_gp[arm].xyz())) <= self.cfg.reached_pos_tol_m
                        and pose_distance(meas_f7[arm], target_f7[arm])[1] <= self.cfg.reached_ang_tol_deg
                        for arm in moving_arms
                    ):
                        break
                    act = _make_joint_action(
                        hold_q["left"], hold_q["right"], transit_g["left"], transit_g["right"]
                    )
                    obs = step_fn(act)
                    total_env_steps += 1

                # Record post-segment grasp-point tracking accuracy
                _, meas_f7, meas_gp, _ = _read_obs_state(obs, self.geom)
                for arm in moving_arms:
                    pe = float(np.linalg.norm(meas_gp[arm].xyz() - target_gp[arm].xyz()))
                    _, ae = pose_distance(meas_f7[arm], target_f7[arm])
                    final_errors[arm] = {"pos_err_m": round(pe, 4), "ang_err_deg": round(ae, 2)}

            # 2. Actuate grippers after arm arrival + physical dwell; hold commanded `hold_q`
            prev_g_cmd = dict(self._last_gripper_cmd)
            g_targets = {
                "left": self._last_gripper_cmd["left"] if kp.left_gripper is None else float(np.clip(kp.left_gripper, 0.0, 1.0)),
                "right": self._last_gripper_cmd["right"] if kp.right_gripper is None else float(np.clip(kp.right_gripper, 0.0, 1.0)),
            }
            if kp.left_gripper is not None or kp.right_gripper is not None:
                _, _, _, cur_g2 = _read_obs_state(obs, self.geom)
                start_g = {
                    "left": cur_g2["left"] if kp.left_gripper is not None else self._last_gripper_cmd["left"],
                    "right": cur_g2["right"] if kp.right_gripper is not None else self._last_gripper_cmd["right"],
                }
                max_dg = max(abs(g_targets["left"] - start_g["left"]), abs(g_targets["right"] - start_g["right"]))
                n_ramp = max(1, int(math.ceil(max_dg / max(self.cfg.gripper_step_per_tick, 1e-3))))
                n_dwell = max(1, int(kp.gripper_dwell_steps))
                for i in range(1, n_ramp + n_dwell + 1):
                    if is_done_fn is not None and is_done_fn():
                        break
                    frac = min(1.0, i / n_ramp)
                    lg = (1.0 - frac) * start_g["left"] + frac * g_targets["left"]
                    rg = (1.0 - frac) * start_g["right"] + frac * g_targets["right"]
                    act = _make_joint_action(hold_q["left"], hold_q["right"], lg, rg)
                    obs = step_fn(act)
                    total_env_steps += 1
                self._last_gripper_cmd["left"] = g_targets["left"]
                self._last_gripper_cmd["right"] = g_targets["right"]

                # Record explicit close/open milestones so multi-step batches never hide grasp outcomes
                _, _, _, post_g = _read_obs_state(obs, self.geom)
                missed_arm: str | None = None
                for arm, req_g in (("left", kp.left_gripper), ("right", kp.right_gripper)):
                    if req_g is None:
                        continue
                    was_open = prev_g_cmd[arm] > self.cfg.gripper_closed_cmd_thresh
                    now_closed = g_targets[arm] <= self.cfg.gripper_closed_cmd_thresh
                    if was_open and now_closed:
                        contact_state = (
                            "closed_empty" if post_g[arm] < self.cfg.gripper_empty_meas_thresh else "holding"
                        )
                        grasp_events.append({
                            "keypose_idx": kp_idx,
                            "arm": arm,
                            "action": "close",
                            "cmd": round(g_targets[arm], 3),
                            "measured": round(post_g[arm], 3),
                            "contact": contact_state,
                        })
                        if contact_state == "closed_empty" and self.cfg.abort_on_empty_grasp:
                            # Early-abort only when a later keypose in this batch opens the same arm
                            # (pick-transport-release batch), so closing a fist to push never false-aborts.
                            has_later_release = any(
                                (
                                    getattr(later_kp, f"{arm}_gripper") is not None
                                    and float(getattr(later_kp, f"{arm}_gripper")) > self.cfg.gripper_closed_cmd_thresh
                                )
                                for later_kp in keyposes[kp_idx + 1 :]
                            )
                            if has_later_release:
                                missed_arm = arm
                    elif (not was_open) and (not now_closed):
                        grasp_events.append({
                            "keypose_idx": kp_idx,
                            "arm": arm,
                            "action": "open",
                            "cmd": round(g_targets[arm], 3),
                            "measured": round(post_g[arm], 3),
                            "contact": "open",
                        })

                completed += 1
                if missed_arm is not None:
                    return self._build_report(
                        "grasp_missed",
                        completed,
                        len(keyposes),
                        total_env_steps,
                        obs,
                        final_errors,
                        f"keypose[{kp_idx}] {missed_arm} gripper closed empty (measured={post_g[missed_arm]:.3f}); aborted remaining transport/release keyposes",
                        grasp_events=grasp_events,
                    )
                continue

            completed += 1

        return self._build_report(
            "reached", completed, len(keyposes), total_env_steps, obs, final_errors, "ok", grasp_events=grasp_events
        )

    def _build_report(
        self,
        status: str,
        completed: int,
        total: int,
        env_steps: int,
        obs: Mapping[str, Any],
        final_errors: dict[str, dict[str, float]],
        reason: str,
        grasp_events: list[dict[str, Any]] | None = None,
    ) -> ExecutionReport:
        _, _, gps, gs = _read_obs_state(obs, self.geom)
        contact: dict[str, str] = {}
        for arm in ARMS:
            cmd = self._last_gripper_cmd[arm]
            if cmd <= self.cfg.gripper_closed_cmd_thresh:
                contact[arm] = "closed_empty" if gs[arm] < self.cfg.gripper_empty_meas_thresh else "holding"
            else:
                contact[arm] = "open"
        return ExecutionReport(
            status=status,
            completed_keyposes=completed,
            total_keyposes=total,
            total_env_steps=env_steps,
            final_grasp_poses={arm: gps[arm].as_dict() for arm in ARMS},
            final_grippers={arm: round(gs[arm], 3) for arm in ARMS},
            gripper_contact=contact,
            grasp_events=list(grasp_events or []),
            final_errors=final_errors,
            reason=reason,
        )
