"""Offline unit tests for Module 1: core/pose_math.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.pose_math import (
    DEFAULT_GEOMETRY,
    GRASP_POINT_OFFSET_M,
    TOP_DOWN_QUAT_WXYZ,
    GraspPose,
    check_bimanual_clearance,
    choose_preferred_arm,
    flange_pose7_to_grasp_pose,
    grasp_pose_to_flange_pose7,
    interpolate_pose7,
    make_pre_grasp_pose,
    minimum_jerk_alpha,
    offset_along_tool_axis,
    parse_partial_grasp_pose,
    pose_distance,
    quat_slerp,
    quat_to_rotmat,
    relative_euler_to_flange_quat,
    robot_xyz_to_world_xyz,
    validate_grasp_pose,
    world_xyz_to_robot_xyz,
)


def test_top_down_points_along_minus_z() -> None:
    R = quat_to_rotmat(np.array(TOP_DOWN_QUAT_WXYZ))
    assert np.allclose(R[:, 0], [0.0, 0.0, -1.0], atol=1e-6)


def test_grasp_flange_offset_top_down() -> None:
    gp = GraspPose(x=0.10, y=0.05, z=0.80, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    flange7 = grasp_pose_to_flange_pose7(gp)
    assert np.allclose(flange7[:3], [0.10, 0.05, 0.80 + GRASP_POINT_OFFSET_M], atol=1e-6)
    gp_back = flange_pose7_to_grasp_pose(flange7)
    assert math.isclose(gp_back.x, gp.x, abs_tol=1e-6)
    assert math.isclose(gp_back.y, gp.y, abs_tol=1e-6)
    assert math.isclose(gp_back.z, gp.z, abs_tol=1e-6)
    assert max(abs(gp_back.pitch_deg), abs(gp_back.roll_deg), abs(gp_back.yaw_deg)) < 1e-5


def test_random_round_trip_invertibility() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        gp = GraspPose(
            x=float(rng.uniform(-0.3, 0.3)),
            y=float(rng.uniform(-0.3, 0.3)),
            z=float(rng.uniform(0.75, 1.15)),
            pitch_deg=float(rng.uniform(-170.0, 170.0)),
            roll_deg=float(rng.uniform(-80.0, 80.0)),
            yaw_deg=float(rng.uniform(-170.0, 170.0)),
        )
        f7 = grasp_pose_to_flange_pose7(gp)
        gp2 = flange_pose7_to_grasp_pose(f7)
        f7_2 = grasp_pose_to_flange_pose7(gp2)
        pos_err, ang_err = pose_distance(f7, f7_2)
        assert pos_err < 1e-6 and ang_err < 1e-5


def test_world_robot_frame_round_trip() -> None:
    # Robot origin in world is (0.0, -0.450, 0.765) -> maps to (0, 0, 0) in robot frame
    p0_r = world_xyz_to_robot_xyz(np.array(DEFAULT_GEOMETRY.robot_origin_w))
    assert np.allclose(p0_r, [0.0, 0.0, 0.0], atol=1e-9)
    # 0.30m forward (+y_w), 0.15m left (-x_w), 0.10m above tabletop (+z_w)
    p_w = np.array([-0.15, -0.15, 0.865])
    p_r = world_xyz_to_robot_xyz(p_w)
    assert np.allclose(p_r, [0.30, 0.15, 0.10], atol=1e-9)
    assert np.allclose(robot_xyz_to_world_xyz(p_r), p_w, atol=1e-9)


def test_slerp_and_interpolate_pose7() -> None:
    q0 = relative_euler_to_flange_quat(0.0, 0.0, 0.0)
    q1 = relative_euler_to_flange_quat(0.0, 0.0, 90.0)
    q_mid = quat_slerp(q0, q1, 0.5)
    # Halfway between 0 deg and 90 deg yaw must be 45 deg from both ends
    _, d0 = pose_distance(np.concatenate([[0, 0, 0], q0]), np.concatenate([[0, 0, 0], q_mid]))
    _, d1 = pose_distance(np.concatenate([[0, 0, 0], q1]), np.concatenate([[0, 0, 0], q_mid]))
    assert abs(d0 - 45.0) < 1e-4 and abs(d1 - 45.0) < 1e-4

    # Sign-flipped quaternion (-q1) must still take shortest arc
    q_mid_neg = quat_slerp(q0, -q1, 0.5)
    _, dn = pose_distance(np.concatenate([[0, 0, 0], q_mid]), np.concatenate([[0, 0, 0], q_mid_neg]))
    assert dn < 1e-6

    p0 = grasp_pose_to_flange_pose7(GraspPose(0.0, 0.0, 0.80, yaw_deg=0.0))
    p1 = grasp_pose_to_flange_pose7(GraspPose(0.2, 0.0, 1.00, yaw_deg=90.0))
    pm = interpolate_pose7(p0, p1, 0.5, smooth=True)
    assert math.isclose(minimum_jerk_alpha(0.5), 0.5, abs_tol=1e-9)
    assert np.allclose(pm[:3], 0.5 * (p0[:3] + p1[:3]), atol=1e-6)


def test_tool_axis_offset_and_pre_grasp() -> None:
    # Top-down grasp: retracting 0.08m along tool axis must raise z by +0.08m
    gp = GraspPose(0.0, 0.0, 0.80, pitch_deg=0.0, roll_deg=0.0, yaw_deg=35.0)
    pre = make_pre_grasp_pose(gp, retreat_m=0.08)
    assert np.allclose([pre.x, pre.y, pre.z], [0.0, 0.0, 0.88], atol=1e-6)
    # Advancing +0.08m from pre must recover original pose exactly
    f_back = offset_along_tool_axis(grasp_pose_to_flange_pose7(pre), +0.08)
    pos_err, ang_err = pose_distance(f_back, grasp_pose_to_flange_pose7(gp))
    assert pos_err < 1e-6 and ang_err < 1e-5


def test_bimanual_clearance_and_arm_preference() -> None:
    lp = GraspPose(-0.15, -0.10, 0.85)
    rp = GraspPose(0.15, -0.10, 0.85)
    safe, dist = check_bimanual_clearance(lp, rp)
    assert safe and math.isclose(dist, 0.30, abs_tol=1e-6)

    rp_close = GraspPose(-0.14, -0.10, 0.85)
    safe2, dist2 = check_bimanual_clearance(lp, rp_close)
    assert not safe2 and dist2 < 0.02

    arm_l, _ = choose_preferred_arm(np.array([-0.20, -0.10, 0.80]))
    arm_r, _ = choose_preferred_arm(np.array([0.20, -0.10, 0.80]))
    assert arm_l == "left" and arm_r == "right"


def test_bounds_and_partial_update() -> None:
    ok_pose = GraspPose(x=-0.10, y=-0.10, z=0.85, yaw_deg=45.0)
    ok, msg = validate_grasp_pose("left", ok_pose)
    assert ok, msg
    ok2, _ = validate_grasp_pose("left", GraspPose(x=1.50, y=1.50, z=0.85))
    assert not ok2
    patched = parse_partial_grasp_pose(ok_pose, {"z": 0.90, "yaw_deg": -30.0})
    assert math.isclose(patched.x, -0.10) and math.isclose(patched.z, 0.90) and math.isclose(patched.yaw_deg, -30.0)


if __name__ == "__main__":
    test_top_down_points_along_minus_z()
    test_grasp_flange_offset_top_down()
    test_random_round_trip_invertibility()
    test_world_robot_frame_round_trip()
    test_slerp_and_interpolate_pose7()
    test_tool_axis_offset_and_pre_grasp()
    test_bimanual_clearance_and_arm_preference()
    test_bounds_and_partial_update()
    print("[PASS] test_pose_math: all 8 test groups passed!")
