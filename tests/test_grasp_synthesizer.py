"""Unit tests for core/grasp_synthesizer.py (antipodal force-closure, stability, 3D collision)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.grasp_synthesizer import GripperGeometry, synthesize_topdown_grasp


def _sample_box_surface(center: np.ndarray, size_xyz: tuple[float, float, float], yaw_deg: float = 0.0) -> np.ndarray:
    """Samples dense surface points on an oriented 3D box."""
    lx, ly, lz = size_xyz
    pts = []
    gx = np.linspace(-lx / 2, lx / 2, 14)
    gy = np.linspace(-ly / 2, ly / 2, 14)
    gz = np.linspace(-lz / 2, lz / 2, 10)
    # 4 vertical side faces
    for y in (-ly / 2, ly / 2):
        X, Z = np.meshgrid(gx, gz)
        pts.append(np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], axis=1))
    for x in (-lx / 2, lx / 2):
        Y, Z = np.meshgrid(gy, gz)
        pts.append(np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], axis=1))
    # Top face
    X, Y = np.meshgrid(gx, gy)
    pts.append(np.stack([X.ravel(), Y.ravel(), np.full(X.size, lz / 2)], axis=1))
    P = np.vstack(pts)
    rad = math.radians(yaw_deg)
    R = np.array([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
    return (P @ R.T) + center


def _sample_cylinder_surface(center_xy: tuple[float, float], z_lo: float, z_hi: float, radius: float) -> np.ndarray:
    thetas = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    zs = np.linspace(z_lo, z_hi, 16)
    T, Z = np.meshgrid(thetas, zs)
    xs = center_xy[0] + radius * np.cos(T.ravel())
    ys = center_xy[1] + radius * np.sin(T.ravel())
    return np.stack([xs, ys, Z.ravel()], axis=1)


def test_elongated_bar_pinches_narrow_axis() -> None:
    """A 14cm x 3cm bar elongated along Y must be pinched across X (yaw ~ 0 deg)."""
    bar = _sample_box_surface(np.array([-0.15, -0.15, 0.795]), (0.030, 0.140, 0.060), yaw_deg=0.0)
    cand = synthesize_topdown_grasp(bar, geom=GripperGeometry(table_z_w=0.765))
    assert cand is not None
    assert abs(cand.yaw_deg) <= 15.0, cand
    assert abs(cand.jaw_width_m - 0.030) < 0.008, cand
    assert cand.antipodal_score > 0.65, cand
    assert cand.collision_free


def test_cylinder_grasps_mid_body_and_avoids_flanking_obstacles() -> None:
    """A 10cm-tall cylinder is grasped at mid-body; flanking X obstacles force rotation to Y (~90 deg)."""
    cx, cy = -0.18, -0.20
    cup = _sample_cylinder_surface((cx, cy), z_lo=0.765, z_hi=0.865, radius=0.028)
    cand_free = synthesize_topdown_grasp(
        cup,
        cam_origin_w=np.array([0.0, -0.60, 1.30]),
        geom=GripperGeometry(table_z_w=0.765),
    )
    assert cand_free is not None
    # Mid-body height (~0.813), NOT fragile top rim (0.865)
    assert 0.785 <= cand_free.xyz_world[2] <= 0.835, cand_free
    assert np.linalg.norm(cand_free.xyz_world[:2] - np.array([cx, cy])) < 0.006, cand_free
    # With symmetric cylinder, bilateral visibility aligns u_jaw nearly orthogonal to cam->obj ray
    cam_xy = np.array([0.0, -0.60])
    view_xy = np.array([cx, cy]) - cam_xy
    view_xy = view_xy / np.linalg.norm(view_xy)
    u_jaw = np.array([-math.cos(math.radians(cand_free.yaw_deg)), -math.sin(math.radians(cand_free.yaw_deg))])
    assert abs(float(np.dot(u_jaw, view_xy))) < 0.25, cand_free

    # Now place two solid obstacles right next to the cup on -X and +X (blocking yaw=0 fingers!)
    obs_l = _sample_box_surface(np.array([cx - 0.044, cy, 0.815]), (0.020, 0.060, 0.090))
    obs_r = _sample_box_surface(np.array([cx + 0.044, cy, 0.815]), (0.020, 0.060, 0.090))
    scene = np.vstack([cup, obs_l, obs_r])
    cand_clutter = synthesize_topdown_grasp(
        cup,
        scene_points_w=scene,
        cam_origin_w=np.array([0.0, -0.60, 1.30]),
        geom=GripperGeometry(table_z_w=0.765),
    )
    assert cand_clutter is not None
    assert cand_clutter.collision_free, cand_clutter
    # Must rotate away from blocked X-axis toward clear Y-axis (|yaw| >= 60 deg)
    assert abs(cand_clutter.yaw_deg) >= 60.0, cand_clutter


def test_tapered_frustum_rejects_narrow_top_rim_via_3d_normals() -> None:
    """A tapered cone/frustum (narrower at top with upward-sloped rim) must be grasped at mid-body."""
    thetas = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    zs = np.linspace(0.765, 0.865, 16)
    T, Z = np.meshgrid(thetas, zs)
    # Radius tapers from 0.033m at base to 0.020m at top
    frac = (Z - 0.765) / 0.100
    R = 0.033 * (1.0 - frac) + 0.020 * frac
    xs = -0.18 + R * np.cos(T)
    ys = -0.22 + R * np.sin(T)
    pts = np.stack([xs.ravel(), ys.ravel(), Z.ravel()], axis=1)
    # Top disk with upward normals (0, 0, 1)
    r_top = np.linspace(0.002, 0.020, 6)
    T2, R2 = np.meshgrid(thetas, r_top)
    top_pts = np.stack([-0.18 + (R2 * np.cos(T2)).ravel(), -0.22 + (R2 * np.sin(T2)).ravel(), np.full(T2.size, 0.865)], axis=1)
    all_pts = np.vstack([pts, top_pts])

    cand = synthesize_topdown_grasp(all_pts, geom=GripperGeometry(table_z_w=0.765))
    assert cand is not None
    # Must grasp mid-body (z <= 0.830), NOT narrow top rim (~0.855-0.865)
    assert cand.xyz_world[2] <= 0.830, cand


if __name__ == "__main__":
    test_elongated_bar_pinches_narrow_axis()
    test_cylinder_grasps_mid_body_and_avoids_flanking_obstacles()
    test_tapered_frustum_rejects_narrow_top_rim_via_3d_normals()
    print("[PASS] test_grasp_synthesizer: all 3 test groups passed!")
