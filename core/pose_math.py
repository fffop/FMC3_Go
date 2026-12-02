"""Module 1: Production-Grade SE(3) Grasp-Point Kinematics & Dual-Arm Geometry Math.

Task-agnostic geometry foundation for dual-arm manipulation (default: ARX X5):
  1. Config-driven `EmbodimentGeometry` (defaults to public ARX X5 URDF geometry).
  2. Bidirectional `world frame <-> robot-centric frame` (+x forward, +y left, +z up above tabletop).
  3. Gimbal-lock-free orientation `(pitch_deg, roll_deg, yaw_deg)` relative to `TOP_DOWN_QUAT_WXYZ`.
  4. Grasp-point (TCP / finger-pad center) <-> wrist flange (`link6`) SE(3) conversion.
  5. Shortest-arc quaternion `quat_slerp`, `interpolate_pose7`, and `minimum_jerk_alpha`.
  6. Tool-axis SE(3) offset (`offset_along_tool_axis`, `make_pre_grasp_pose`) for arbitrary approach angles.
  7. Single-arm reach validation, dual-arm TCP clearance check, and kinematic arm preference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

ARMS: tuple[str, ...] = ("left", "right")


@dataclass(frozen=True)
class EmbodimentGeometry:
    """Config-driven physical geometry of a dual-arm tabletop manipulator."""

    # Canonical straight-down flange orientation (w, x, y, z): flange +x -> world -z
    top_down_quat_wxyz: tuple[float, float, float, float] = (0.5, -0.5, 0.5, 0.5)
    # Distance from wrist flange (link6) origin to finger-pad center along flange +x (X5A.urdf)
    grasp_point_offset_m: float = 0.1501
    # World-frame arm base origins (m) and shoulder vertical offset (X5A.urdf: joint1 0.0605 + joint2 0.04)
    left_base_origin_w: tuple[float, float, float] = (-0.300, -0.450, 0.765)
    right_base_origin_w: tuple[float, float, float] = (0.300, -0.450, 0.765)
    shoulder_z_offset_m: float = 0.1005
    # Robot-centric frame origin in world coordinates (midway between bases at tabletop height)
    robot_origin_w: tuple[float, float, float] = (0.0, -0.450, 0.765)
    # Rotation taking world vectors to robot-centric frame: +x forward (+y_w), +y left (-x_w), +z up (+z_w)
    world_to_robot_mat: tuple[tuple[float, float, float], ...] = (
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    # X5A.urdf kinematic chain (0.264 + 0.245 + 0.068 + 0.029 = 0.606 m shoulder->flange)
    max_flange_reach_m: float = 0.66
    max_grasp_reach_m: float = 0.74
    min_world_z_m: float = 0.68
    max_world_z_m: float = 1.50
    min_bimanual_tcp_clearance_m: float = 0.04
    bimanual_retract_clearance_m: float = 0.16
    finger_length_m: float = 0.08
    # Single source of truth for tabletop height & perception workspace ROI
    table_z_w: float = 0.765
    workspace_x_bounds: tuple[float, float] = (-0.65, 0.65)
    workspace_y_bounds: tuple[float, float] = (-0.55, 0.55)
    workspace_z_bounds: tuple[float, float] = (0.70, 1.35)

    def base_origin_w(self, arm: str) -> np.ndarray:
        if arm == "left":
            return np.array(self.left_base_origin_w, dtype=np.float64)
        if arm == "right":
            return np.array(self.right_base_origin_w, dtype=np.float64)
        raise ValueError(f"Invalid arm {arm!r}; expected one of {ARMS}")

    def shoulder_origin_w(self, arm: str) -> np.ndarray:
        base = self.base_origin_w(arm)
        base[2] += float(self.shoulder_z_offset_m)
        return base


DEFAULT_GEOMETRY = EmbodimentGeometry()

# Backward-compatible module constants (sourced from DEFAULT_GEOMETRY)
TOP_DOWN_QUAT_WXYZ = DEFAULT_GEOMETRY.top_down_quat_wxyz
GRASP_POINT_OFFSET_M = DEFAULT_GEOMETRY.grasp_point_offset_m
ARM_BASE_ORIGIN_W = {
    "left": DEFAULT_GEOMETRY.left_base_origin_w,
    "right": DEFAULT_GEOMETRY.right_base_origin_w,
}
MAX_GRASP_REACH_M = DEFAULT_GEOMETRY.max_grasp_reach_m
MIN_WORLD_Z_M = DEFAULT_GEOMETRY.min_world_z_m
MAX_WORLD_Z_M = DEFAULT_GEOMETRY.max_world_z_m

ANGLE_BOUNDS_DEG: dict[str, tuple[float, float]] = {
    "pitch_deg": (-180.0, 180.0),
    "roll_deg": (-135.0, 135.0),
    "yaw_deg": (-180.0, 180.0),
}
GRIPPER_BOUNDS: tuple[float, float] = (0.0, 1.0)


@dataclass(frozen=True)
class GraspPose:
    """World-frame grasp-point (TCP) pose in singularity-free coordinates."""

    x: float
    y: float
    z: float
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    yaw_deg: float = 0.0

    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def as_dict(self, decimals_m: int = 4, decimals_deg: int = 1) -> dict[str, float]:
        return {
            "x": round(float(self.x), decimals_m),
            "y": round(float(self.y), decimals_m),
            "z": round(float(self.z), decimals_m),
            "pitch_deg": round(float(self.pitch_deg), decimals_deg),
            "roll_deg": round(float(self.roll_deg), decimals_deg),
            "yaw_deg": round(float(self.yaw_deg), decimals_deg),
        }


# --------------------------------------------------------------------------- #
# Quaternion & Rotation Matrix Primitives
# --------------------------------------------------------------------------- #

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("Zero-norm quaternion")
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_slerp(q0_wxyz: np.ndarray, q1_wxyz: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation (SLERP) on unit quaternions."""
    t = float(np.clip(alpha, 0.0, 1.0))
    q0 = quat_normalize(q0_wxyz)
    q1 = quat_normalize(q1_wxyz)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * q0 + t * q1)
    theta = math.acos(float(np.clip(dot, -1.0, 1.0)))
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    return quat_normalize(w0 * q0 + w1 * q1)


def minimum_jerk_alpha(u: float) -> float:
    """Smooth 5th-order minimum-jerk time scaling s(u) = 10u^3 - 15u^4 + 6u^5 for u in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def interpolate_pose7(p0: np.ndarray, p1: np.ndarray, alpha: float, smooth: bool = False) -> np.ndarray:
    """Interpolates 7-D SE(3) poses [x,y,z,qw,qx,qy,qz] using LERP + shortest-arc SLERP."""
    a = minimum_jerk_alpha(alpha) if smooth else float(np.clip(alpha, 0.0, 1.0))
    p0 = np.asarray(p0, dtype=np.float64).reshape(7)
    p1 = np.asarray(p1, dtype=np.float64).reshape(7)
    pos = (1.0 - a) * p0[:3] + a * p1[:3]
    quat = quat_slerp(p0[3:7], p1[3:7], a)
    return np.concatenate([pos, quat])


def _rx(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Frame Transforms: World <-> Robot-Centric & Grasp-Point <-> Flange
# --------------------------------------------------------------------------- #

def world_xyz_to_robot_xyz(
    xyz_w: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> np.ndarray:
    """Converts world position (m) to robot-centric frame (+x forward, +y left, +z above tabletop)."""
    p_w = np.asarray(xyz_w, dtype=np.float64).reshape(3)
    origin_w = np.array(geom.robot_origin_w, dtype=np.float64)
    R_w2r = np.array(geom.world_to_robot_mat, dtype=np.float64)
    return R_w2r @ (p_w - origin_w)


def robot_xyz_to_world_xyz(
    xyz_r: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> np.ndarray:
    """Inverse of world_xyz_to_robot_xyz: converts robot-centric position (m) to world frame (m)."""
    p_r = np.asarray(xyz_r, dtype=np.float64).reshape(3)
    origin_w = np.array(geom.robot_origin_w, dtype=np.float64)
    R_w2r = np.array(geom.world_to_robot_mat, dtype=np.float64)
    return R_w2r.T @ p_r + origin_w


def relative_euler_to_flange_quat(
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
) -> np.ndarray:
    """Converts (pitch_deg, roll_deg, yaw_deg) relative to TOP_DOWN into world flange quat (w, x, y, z)."""
    R_top = quat_to_rotmat(np.array(geom.top_down_quat_wxyz, dtype=np.float64))
    R_rel = _rz(math.radians(yaw_deg)) @ _ry(math.radians(roll_deg)) @ _rx(math.radians(pitch_deg))
    return rotmat_to_quat(R_rel @ R_top)


def flange_quat_to_relative_euler(
    q_wxyz: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> tuple[float, float, float]:
    """Inverse of relative_euler_to_flange_quat: returns (pitch_deg, roll_deg, yaw_deg)."""
    R_top = quat_to_rotmat(np.array(geom.top_down_quat_wxyz, dtype=np.float64))
    R_flange = quat_to_rotmat(q_wxyz)
    R_rel = R_flange @ R_top.T
    sin_roll = float(np.clip(-R_rel[2, 0], -1.0, 1.0))
    roll = math.asin(sin_roll)
    cos_roll = math.cos(roll)
    if abs(cos_roll) > 1e-7:
        pitch = math.atan2(R_rel[2, 1], R_rel[2, 2])
        yaw = math.atan2(R_rel[1, 0], R_rel[0, 0])
    else:
        pitch = 0.0
        yaw = math.atan2(-R_rel[0, 1], R_rel[1, 1])
    return (math.degrees(pitch), math.degrees(roll), math.degrees(yaw))


def grasp_pose_to_flange_pose7(
    pose: GraspPose, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> np.ndarray:
    """Converts GraspPose (finger-pad center) to 7-D world flange pose [x,y,z,qw,qx,qy,qz]."""
    q_wxyz = relative_euler_to_flange_quat(pose.pitch_deg, pose.roll_deg, pose.yaw_deg, geom=geom)
    R_flange = quat_to_rotmat(q_wxyz)
    tool_axis_w = R_flange[:, 0]
    p_flange = pose.xyz() - geom.grasp_point_offset_m * tool_axis_w
    return np.concatenate([p_flange, q_wxyz])


def flange_pose7_to_grasp_pose(
    pose7: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> GraspPose:
    """Converts 7-D world flange pose [x,y,z,qw,qx,qy,qz] to GraspPose (finger-pad center)."""
    arr = np.asarray(pose7, dtype=np.float64).reshape(7)
    p_flange = arr[:3]
    q_wxyz = quat_normalize(arr[3:7])
    R_flange = quat_to_rotmat(q_wxyz)
    p_grasp = p_flange + geom.grasp_point_offset_m * R_flange[:, 0]
    pitch_deg, roll_deg, yaw_deg = flange_quat_to_relative_euler(q_wxyz, geom=geom)
    return GraspPose(
        x=float(p_grasp[0]),
        y=float(p_grasp[1]),
        z=float(p_grasp[2]),
        pitch_deg=float(pitch_deg),
        roll_deg=float(roll_deg),
        yaw_deg=float(yaw_deg),
    )


def flange_pose7_to_tcp_pose7(
    flange_pose7: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> np.ndarray:
    """Converts 7-D world wrist-flange pose to 7-D world TCP (grasp-point) pose."""
    return offset_along_tool_axis(flange_pose7, float(geom.grasp_point_offset_m))


def tcp_pose7_to_flange_pose7(
    tcp_pose7: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> np.ndarray:
    """Converts 7-D world TCP (grasp-point) pose back to 7-D world wrist-flange pose."""
    return offset_along_tool_axis(tcp_pose7, -float(geom.grasp_point_offset_m))


def rotate_flange_pose7_about_tool_axis(
    flange_pose7: np.ndarray, angle_deg: float
) -> np.ndarray:
    """Rotates a 7-D flange pose around its local tool approach axis (flange +x).

    For a symmetric parallel-jaw gripper, `angle_deg=180.0` produces the exact same
    flange position, TCP position, and physical finger grasp geometry while flipping
    the wrist roll branch (helps avoid joint6 limits).
    """
    arr = np.asarray(flange_pose7, dtype=np.float64).reshape(7).copy()
    R_new = quat_to_rotmat(arr[3:7]) @ _rx(math.radians(float(angle_deg)))
    arr[3:7] = rotmat_to_quat(R_new)
    return arr


def offset_along_tool_axis(pose7: np.ndarray, dist_m: float) -> np.ndarray:
    """Translates a 7-D pose along its local tool approach axis (flange +x).

    Positive dist_m advances forward along the gripper pointing direction;
    negative dist_m retracts cleanly backward (e.g. pre-grasp or post-insert pull-out).
    """
    arr = np.asarray(pose7, dtype=np.float64).reshape(7).copy()
    R = quat_to_rotmat(arr[3:7])
    arr[:3] = arr[:3] + float(dist_m) * R[:, 0]
    return arr


def make_pre_grasp_pose(
    pose: GraspPose, retreat_m: float = 0.08, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> GraspPose:
    """Computes a pre-grasp pose retracted by `retreat_m` backward along the tool approach axis."""
    f7 = grasp_pose_to_flange_pose7(pose, geom=geom)
    f7_pre = offset_along_tool_axis(f7, -abs(float(retreat_m)))
    return flange_pose7_to_grasp_pose(f7_pre, geom=geom)


# --------------------------------------------------------------------------- #
# Safety Validation, Distance & Dual-Arm Geometry Helpers
# --------------------------------------------------------------------------- #

def validate_grasp_pose(
    arm: str, pose: GraspPose, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> tuple[bool, str]:
    """Checks finite values, angle domain, z floor/ceiling, and spherical reach from arm base."""
    if arm not in ARMS:
        return False, f"Invalid arm {arm!r}; expected one of {ARMS}"
    vals = (pose.x, pose.y, pose.z, pose.pitch_deg, pose.roll_deg, pose.yaw_deg)
    if not all(math.isfinite(v) for v in vals):
        return False, "Non-finite value in GraspPose"
    if not (geom.min_world_z_m <= pose.z <= geom.max_world_z_m):
        return False, f"z={pose.z:.3f}m outside [{geom.min_world_z_m}, {geom.max_world_z_m}]"
    for name, val in (("pitch_deg", pose.pitch_deg), ("roll_deg", pose.roll_deg), ("yaw_deg", pose.yaw_deg)):
        lo, hi = ANGLE_BOUNDS_DEG[name]
        if not (lo <= val <= hi):
            return False, f"{name}={val:.1f} outside [{lo}, {hi}]"
    dist = float(np.linalg.norm(pose.xyz() - geom.base_origin_w(arm)))
    if dist > geom.max_grasp_reach_m:
        return False, f"Distance {dist:.3f}m from {arm} base exceeds max_grasp_reach_m={geom.max_grasp_reach_m}m"
    flange_xyz = grasp_pose_to_flange_pose7(pose, geom=geom)[:3]
    flange_dist = float(np.linalg.norm(flange_xyz - geom.shoulder_origin_w(arm)))
    if flange_dist > geom.max_flange_reach_m:
        return (
            False,
            f"Flange distance {flange_dist:.3f}m from {arm} shoulder exceeds "
            f"max_flange_reach_m={geom.max_flange_reach_m}m",
        )
    return True, "ok"


def check_bimanual_clearance(
    left_pose: GraspPose,
    right_pose: GraspPose,
    min_dist_m: float | None = None,
    geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
) -> tuple[bool, float]:
    """Returns (is_safe, tcp_distance_m) checking dual-arm TCP separation against self-collision."""
    thresh = geom.min_bimanual_tcp_clearance_m if min_dist_m is None else float(min_dist_m)
    dist = float(np.linalg.norm(left_pose.xyz() - right_pose.xyz()))
    return (dist >= thresh), dist


def choose_preferred_arm(
    xyz_w: np.ndarray, geom: EmbodimentGeometry = DEFAULT_GEOMETRY
) -> tuple[str, dict[str, float]]:
    """Pure kinematic arm selection by Euclidean reach distance from each arm's base."""
    p = np.asarray(xyz_w, dtype=np.float64).reshape(3)
    dists = {arm: float(np.linalg.norm(p - geom.base_origin_w(arm))) for arm in ARMS}
    best = "left" if dists["left"] <= dists["right"] else "right"
    return best, dists


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Returns (position_error_m, orientation_error_deg) between two 7-D poses [x,y,z,qw,qx,qy,qz]."""
    a = np.asarray(a, dtype=np.float64).reshape(7)
    b = np.asarray(b, dtype=np.float64).reshape(7)
    pos_err = float(np.linalg.norm(a[:3] - b[:3]))
    qa = quat_normalize(a[3:7])
    qb = quat_normalize(b[3:7])
    dot = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
    ang_deg = math.degrees(2.0 * math.acos(dot))
    return pos_err, ang_deg


def parse_partial_grasp_pose(current: GraspPose, patch: Mapping[str, float]) -> GraspPose:
    """Applies a partial target dict (x, y, z, pitch_deg, roll_deg, yaw_deg) onto current GraspPose."""
    return GraspPose(
        x=float(patch.get("x", current.x)),
        y=float(patch.get("y", current.y)),
        z=float(patch.get("z", current.z)),
        pitch_deg=float(patch.get("pitch_deg", current.pitch_deg)),
        roll_deg=float(patch.get("roll_deg", current.roll_deg)),
        yaw_deg=float(patch.get("yaw_deg", current.yaw_deg)),
    )
