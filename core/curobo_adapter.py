"""Robot-only CuRobo PlannerBackend adapter for RoboDojo ARX X5.

Uses strictly robot-kinematics planning (`robot_manager.planner` and `robot_manager.ik_solver`).
Never accesses simulator scene objects, meshes, or ground-truth object poses.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np


class RoboDojoCuRoboAdapter:
    """Implements `PlannerBackend` (`plan_joint_path` + `solve_ik`) on RoboDojo's ARX X5."""

    def __init__(self, robot_manager: Any, env_idx: int = 0) -> None:
        self._mgr = robot_manager
        self._env_idx = int(env_idx)

    def _get_robot(self, arm: str) -> Any:
        return self._mgr.get_robot_by_arm_name(f"{arm}_arm")

    def plan_joint_path(
        self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray
    ) -> np.ndarray | None:
        robot = self._get_robot(arm)
        planner = self._mgr.planner.get(robot.robot_name)
        if planner is None:
            return None
        res = planner.plan_path(
            np.asarray(current_joints, dtype=np.float32),
            np.asarray(target_flange7, dtype=np.float32).tolist(),
            real_robot_pose=copy.deepcopy(robot.entity_origin_pose),
        )
        if not isinstance(res, dict) or res.get("status") != "Success":
            return None
        pos = res.get("position")
        if pos is None or len(pos) == 0:
            return None
        return np.asarray(pos, dtype=np.float64)

    def plan_joint_to_joint(
        self, arm: str, current_joints: np.ndarray, goal_joints: np.ndarray
    ) -> np.ndarray | None:
        robot = self._get_robot(arm)
        planner = self._mgr.planner.get(robot.robot_name)
        if planner is None or not hasattr(planner, "plan_joint"):
            return None
        res = planner.plan_joint(
            np.asarray(current_joints, dtype=np.float32),
            np.asarray(goal_joints, dtype=np.float32),
        )
        if not isinstance(res, dict) or res.get("status") != "Success":
            return None
        pos = res.get("position")
        if pos is None or len(pos) == 0:
            return None
        return np.asarray(pos, dtype=np.float64)

    def solve_ik(
        self,
        arm: str,
        current_joints: np.ndarray,
        target_flange7: np.ndarray,
        max_pos_err_m: float = 0.015,
        max_rot_err_rad: float = 0.15,
    ) -> np.ndarray | None:
        from utils.transformer import calculate_target_pose

        robot = self._get_robot(arm)
        ik_planner = self._mgr.ik_solver.get(robot.robot_name)
        if ik_planner is None:
            return None
        cur_q = np.asarray(current_joints, dtype=np.float32).reshape(-1)
        target = calculate_target_pose(
            list(robot.entity_origin_pose),
            ik_planner.robot_origin_pose,
            np.asarray(target_flange7, dtype=np.float64).tolist(),
        )
        pos, quat = ik_planner._trans_from_world_to_base(
            np.array(ik_planner.robot_origin_pose, dtype=np.float32),
            np.array(target, dtype=np.float32),
        )
        pos = pos + np.asarray(ik_planner.frame_bias, dtype=np.float32)
        result = ik_planner.ik_solver.solve_pose(
            goal_tool_poses=ik_planner._build_goal_pose(pos, quat),
            current_state=ik_planner._build_joint_state(cur_q),
            return_seeds=16,
        )
        if result.success is None:
            return None
        names = list(result.js_solution.joint_names)
        positions = result.js_solution.position.detach().cpu().numpy().reshape(-1, len(names))
        j_idx = [names.index(n) for n in ik_planner.active_joints_name]
        succ = result.success.detach().cpu().numpy().reshape(-1)
        pos_errs = getattr(result, "position_error", None)
        rot_errs = getattr(result, "rotation_error", None)
        pos_errs_np = pos_errs.detach().cpu().numpy().reshape(-1) if pos_errs is not None else None
        rot_errs_np = rot_errs.detach().cpu().numpy().reshape(-1) if rot_errs is not None else None

        best_q: np.ndarray | None = None
        best_jump = float("inf")
        for i, ok in enumerate(succ):
            if not ok:
                continue
            if pos_errs_np is not None and i < len(pos_errs_np) and float(pos_errs_np[i]) > max_pos_err_m:
                continue
            if rot_errs_np is not None and i < len(rot_errs_np) and float(rot_errs_np[i]) > max_rot_err_rad:
                continue
            cand = positions[i, j_idx].astype(np.float64)
            cand = cand - 2.0 * np.pi * np.round((cand - cur_q) / (2.0 * np.pi))
            jump = float(np.max(np.abs(cand - cur_q)))
            if jump < best_jump:
                best_jump = jump
                best_q = cand
        return best_q
