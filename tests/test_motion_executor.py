"""Offline unit tests for Module 2: core/motion_executor.py (zero RoboDojo rollouts)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.motion_executor import ExecutorConfig, KeyposeMotionExecutor, KeyposeStep
from core.pose_math import (
    GraspPose,
    flange_pose7_to_grasp_pose,
    flange_pose7_to_tcp_pose7,
    grasp_pose_to_flange_pose7,
    rotate_flange_pose7_about_tool_axis,
)


class MockPlanner:
    """Simple reversible 6-DoF mock planner encoding flange pose directly in 6D joints for offline testing."""

    def __init__(self, fail_arm: str | None = None) -> None:
        self.fail_arm = fail_arm
        self.joint_calls = 0
        self.ik_calls = 0

    @staticmethod
    def _flange_to_q(f7: np.ndarray) -> np.ndarray:
        gp = flange_pose7_to_grasp_pose(f7)
        return np.array([gp.x, gp.y, gp.z, gp.pitch_deg / 180.0, gp.roll_deg / 180.0, gp.yaw_deg / 180.0])

    @staticmethod
    def _q_to_flange(q: np.ndarray) -> np.ndarray:
        gp = GraspPose(q[0], q[1], q[2], q[3] * 180.0, q[4] * 180.0, q[5] * 180.0)
        return grasp_pose_to_flange_pose7(gp)

    def plan_joint_path(self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray) -> np.ndarray | None:
        self.joint_calls += 1
        if arm == self.fail_arm:
            return None
        q_goal = self._flange_to_q(target_flange7)
        return np.linspace(current_joints, q_goal, 8)[1:]

    def solve_ik(self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray) -> np.ndarray | None:
        self.ik_calls += 1
        if arm == self.fail_arm:
            return None
        return self._flange_to_q(target_flange7)


class MockSim:
    """Minimal offline simulator tracking joint commands (with optional stall injection)."""

    def __init__(self, freeze_left_after: int | None = None) -> None:
        self.freeze_left_after = freeze_left_after
        self.steps = 0
        self.history: list[dict[str, Any]] = []
        self.q = {
            "left": MockPlanner._flange_to_q(grasp_pose_to_flange_pose7(GraspPose(-0.20, -0.20, 0.90))),
            "right": MockPlanner._flange_to_q(grasp_pose_to_flange_pose7(GraspPose(0.20, -0.20, 0.90))),
        }
        self.g = {"left": 1.0, "right": 1.0}

    def obs(self) -> dict[str, Any]:
        return {
            "state": {
                "left_arm_joint_state": self.q["left"].copy(),
                "right_arm_joint_state": self.q["right"].copy(),
                "left_ee_pose": MockPlanner._q_to_flange(self.q["left"]),
                "right_ee_pose": MockPlanner._q_to_flange(self.q["right"]),
                "left_ee_joint_state": np.array([self.g["left"]]),
                "right_ee_joint_state": np.array([self.g["right"]]),
            }
        }

    def step(self, action: dict[str, Any]) -> Mapping[str, Any]:
        self.steps += 1
        self.history.append(action)
        if self.freeze_left_after is None or self.steps <= self.freeze_left_after:
            self.q["left"] = np.asarray(action["left_arm_joint_state"], dtype=np.float64)
        self.q["right"] = np.asarray(action["right_arm_joint_state"], dtype=np.float64)
        self.g["left"] = float(action["left_ee_joint_state"][0])
        self.g["right"] = float(action["right_ee_joint_state"][0])
        return self.obs()


def test_joint_and_cartesian_keypose_sequence_with_dwell() -> None:
    planner = MockPlanner()
    sim = MockSim()
    ex = KeyposeMotionExecutor(planner, cfg=ExecutorConfig(max_joint_step_normal_rad=0.05, max_joint_step_slow_rad=0.02))

    seq = [
        KeyposeStep(left={"x": -0.12, "y": -0.15, "z": 0.88, "yaw_deg": 45.0}, mode="joint", speed="normal"),
        KeyposeStep(left={"z": 0.80}, left_gripper=0.0, mode="cartesian", speed="slow", gripper_dwell_steps=5),
        KeyposeStep(left={"z": 0.92}, mode="cartesian", speed="normal"),
    ]
    rep = ex.execute_keyposes(seq, sim.obs(), sim.step)
    assert rep.status == "reached", rep
    assert rep.completed_keyposes == 3
    assert planner.joint_calls == 1 and planner.ik_calls > 1
    assert abs(rep.final_grasp_poses["left"]["z"] - 0.92) < 1e-4
    assert abs(rep.final_grasp_poses["left"]["yaw_deg"] - 45.0) < 1e-3
    assert abs(rep.final_grippers["left"] - 0.0) < 1e-3
    # Verify every emitted action uses pure RoboDojo joint schema
    for a in sim.history:
        assert set(a.keys()) == {"left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state"}


def test_bimanual_sync_and_self_collision_guard() -> None:
    planner = MockPlanner()
    sim = MockSim()
    ex = KeyposeMotionExecutor(planner)

    # Safe synchronized dual-arm move
    rep = ex.execute_keyposes(
        [KeyposeStep(left={"x": -0.15, "y": -0.10, "z": 0.85}, right={"x": 0.15, "y": -0.10, "z": 0.85})],
        sim.obs(), sim.step,
    )
    assert rep.status == "reached"
    assert abs(rep.final_grasp_poses["left"]["x"] - (-0.15)) < 1e-4
    assert abs(rep.final_grasp_poses["right"]["x"] - 0.15) < 1e-4

    # Self-collision rejected before sending any step
    steps_before = sim.steps
    rep_bad = ex.execute_keyposes(
        [KeyposeStep(left={"x": 0.0, "y": -0.10, "z": 0.85}, right={"x": 0.01, "y": -0.10, "z": 0.85})],
        sim.obs(), sim.step,
    )
    assert rep_bad.status == "bimanual_collision_rejected"
    assert sim.steps == steps_before


def test_bounds_ik_failure_and_online_stall_abort() -> None:
    # 1. Bounds rejected
    ex = KeyposeMotionExecutor(MockPlanner())
    sim = MockSim()
    r1 = ex.execute_keyposes([KeyposeStep(left={"x": 2.0, "y": 0.0, "z": 0.85})], sim.obs(), sim.step)
    assert r1.status == "bounds_rejected" and sim.steps == 0

    # 2. IK failure
    ex_fail = KeyposeMotionExecutor(MockPlanner(fail_arm="left"))
    r2 = ex_fail.execute_keyposes([KeyposeStep(left={"x": -0.10, "y": -0.10, "z": 0.85})], sim.obs(), sim.step)
    assert r2.status == "ik_failed" and sim.steps == 0

    # 3. Online stall aborts multi-keypose sequence early
    sim_stall = MockSim(freeze_left_after=2)
    ex_stall = KeyposeMotionExecutor(
        MockPlanner(), cfg=ExecutorConfig(max_joint_step_normal_rad=0.01, stall_window_steps=4)
    )
    r3 = ex_stall.execute_keyposes(
        [
            KeyposeStep(left={"x": -0.05, "y": -0.05, "z": 0.80}, mode="joint"),
            KeyposeStep(left={"z": 0.95}, mode="cartesian"),
        ],
        sim_stall.obs(),
        sim_stall.step,
    )
    assert r3.status == "stalled", r3
    assert r3.completed_keyposes == 0
    assert sim_stall.steps <= 8  # aborted early instead of running entire trajectory


def test_tcp_cartesian_pivot_keeps_fingertips_stationary() -> None:
    """Pure TCP orientation change in cartesian mode must pivot around fingertips, not flange."""
    planner = MockPlanner()
    sim = MockSim()
    ex = KeyposeMotionExecutor(planner, cfg=ExecutorConfig(max_joint_step_normal_rad=0.2))
    start_xyz = np.array([-0.20, -0.20, 0.90])
    rep = ex.execute_keyposes(
        [KeyposeStep(left={"pitch_deg": 40.0, "yaw_deg": 60.0}, mode="cartesian")],
        sim.obs(),
        sim.step,
    )
    assert rep.status == "reached", rep
    for act in sim.history:
        q_l = np.asarray(act["left_arm_joint_state"], dtype=np.float64)
        gp = flange_pose7_to_grasp_pose(MockPlanner._q_to_flange(q_l))
        assert float(np.linalg.norm(gp.xyz() - start_xyz)) < 1e-4, f"TCP drifted to {gp.xyz()}"


def test_parallel_jaw_180_symmetry_and_curved_joint_path() -> None:
    """180-deg tool-axis symmetry leaves TCP/flange xyz invariant and rescues joint6-limited poses."""
    f7 = grasp_pose_to_flange_pose7(GraspPose(-0.15, -0.15, 0.85, pitch_deg=15.0, yaw_deg=20.0))
    f7_sym = rotate_flange_pose7_about_tool_axis(f7, 180.0)
    assert float(np.linalg.norm(f7[:3] - f7_sym[:3])) < 1e-12
    assert float(np.linalg.norm(flange_pose7_to_tcp_pose7(f7)[:3] - flange_pose7_to_tcp_pose7(f7_sym)[:3])) < 1e-12

    class SymmetryAndCurvePlanner(MockPlanner):
        def plan_joint_path(self, arm: str, current_joints: np.ndarray, target_flange7: np.ndarray) -> np.ndarray | None:
            self.joint_calls += 1
            gp = flange_pose7_to_grasp_pose(target_flange7)
            # Reject nominal yaw ~ 0, accept 180-deg symmetric branch
            if abs(gp.yaw_deg) < 90.0:
                return None
            q_goal = self._flange_to_q(target_flange7)
            # Build a curved detour that moves away from goal for 8 steps before approaching
            mid = current_joints.copy()
            mid[2] += 0.12
            seg1 = np.linspace(current_joints, mid, 9)[1:]
            seg2 = np.linspace(mid, q_goal, 9)[1:]
            return np.vstack([seg1, seg2])

    sim = MockSim()
    ex = KeyposeMotionExecutor(
        SymmetryAndCurvePlanner(),
        cfg=ExecutorConfig(max_joint_step_normal_rad=0.04, stall_window_steps=4),
    )
    rep = ex.execute_keyposes(
        [KeyposeStep(left={"x": -0.15, "y": -0.15, "z": 0.85, "yaw_deg": 0.0}, left_gripper=0.0, mode="joint")],
        sim.obs(),
        sim.step,
    )
    assert rep.status == "reached", rep
    assert rep.final_errors["left"]["ang_err_deg"] < 0.2
    assert rep.gripper_contact["left"] == "closed_empty"


def test_pd_settling_and_hold_commanded_q_during_dwell() -> None:
    """PD lag settles via max_settle_steps and gripper dwell holds commanded terminal q."""
    planner = MockPlanner()

    class LaggySim(MockSim):
        def step(self, action: dict[str, Any]) -> Mapping[str, Any]:
            self.steps += 1
            self.history.append(action)
            # First-order PD lag (50% per tick) + simulated grasped object width 0.45
            cmd_l = np.asarray(action["left_arm_joint_state"], dtype=np.float64)
            self.q["left"] = 0.5 * self.q["left"] + 0.5 * cmd_l
            self.q["right"] = np.asarray(action["right_arm_joint_state"], dtype=np.float64)
            self.g["left"] = max(0.45, float(action["left_ee_joint_state"][0]))
            self.g["right"] = float(action["right_ee_joint_state"][0])
            return self.obs()

    sim = LaggySim()
    ex = KeyposeMotionExecutor(planner, cfg=ExecutorConfig(max_settle_steps=6))
    rep = ex.execute_keyposes(
        [KeyposeStep(left={"x": -0.15, "y": -0.15, "z": 0.85}, left_gripper=0.0, mode="cartesian", gripper_dwell_steps=3)],
        sim.obs(),
        sim.step,
    )
    assert rep.status == "reached", rep
    assert abs(rep.final_grasp_poses["left"]["z"] - 0.85) < 0.002
    assert rep.gripper_contact["left"] == "holding"
    # Verify last dwell command held the exact target z=0.85, not a lagging measured z
    last_cmd_gp = flange_pose7_to_grasp_pose(MockPlanner._q_to_flange(np.asarray(sim.history[-1]["left_arm_joint_state"])))
    assert abs(last_cmd_gp.z - 0.85) < 1e-6


def test_grasp_milestones_and_empty_grasp_early_abort() -> None:
    """Empty grasp in a close->open batch aborts early; closed-fist push (no later open) does not."""
    planner = MockPlanner()

    # 1. Pick-transport-release batch where close ends closed_empty (g=0.0) -> must early-abort at kp[1]
    sim1 = MockSim()
    ex1 = KeyposeMotionExecutor(planner)
    rep1 = ex1.execute_keyposes(
        [
            KeyposeStep(left={"x": -0.15, "y": -0.15, "z": 0.85}, mode="joint"),
            KeyposeStep(left={"z": 0.80}, left_gripper=0.0, mode="cartesian", gripper_dwell_steps=3),
            KeyposeStep(left={"z": 0.92}, mode="cartesian"),
            KeyposeStep(left={"x": -0.10, "y": -0.10, "z": 0.85}, left_gripper=1.0, mode="joint", gripper_dwell_steps=3),
        ],
        sim1.obs(),
        sim1.step,
    )
    assert rep1.status == "grasp_missed", rep1
    assert rep1.completed_keyposes == 2, rep1
    assert len(rep1.grasp_events) == 1
    assert rep1.grasp_events[0]["contact"] == "closed_empty"
    assert rep1.grasp_events[0]["keypose_idx"] == 1

    # 2. Closed-fist push batch (close at kp[0], push at kp[1], NO later open) -> must NOT abort
    sim2 = MockSim()
    ex2 = KeyposeMotionExecutor(planner)
    rep2 = ex2.execute_keyposes(
        [
            KeyposeStep(left={"x": -0.15, "y": -0.15, "z": 0.85}, left_gripper=0.0, mode="joint", gripper_dwell_steps=2),
            KeyposeStep(left={"x": -0.12}, mode="cartesian"),
        ],
        sim2.obs(),
        sim2.step,
    )
    assert rep2.status == "reached", rep2
    assert rep2.completed_keyposes == 2
    assert len(rep2.grasp_events) == 1 and rep2.grasp_events[0]["contact"] == "closed_empty"


if __name__ == "__main__":
    test_joint_and_cartesian_keypose_sequence_with_dwell()
    test_bimanual_sync_and_self_collision_guard()
    test_bounds_ik_failure_and_online_stall_abort()
    test_tcp_cartesian_pivot_keeps_fingertips_stationary()
    test_parallel_jaw_180_symmetry_and_curved_joint_path()
    test_pd_settling_and_hold_commanded_q_during_dwell()
    test_grasp_milestones_and_empty_grasp_early_abort()
    print("[PASS] test_motion_executor: all 7 test groups passed!")
