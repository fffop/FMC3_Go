"""Unit Tests for First-Principles 2D Rigid Shape Alignment & Push Staging Geometry."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.shape_align import align_2d_point_sets, compute_push_staging_xy


def _make_asymmetric_t_points(center=(0.0, 0.0), yaw_deg: float = 0.0) -> np.ndarray:
    """Generates a dense 2D asymmetric T-shaped point cloud in meters."""
    pts = []
    # Crossbar: x in [-0.06, 0.06], y in [0.02, 0.05]
    for x in np.linspace(-0.06, 0.06, 25):
        for y in np.linspace(0.02, 0.05, 7):
            pts.append([x, y])
    # Stem: x in [-0.015, 0.015], y in [-0.06, 0.02]
    for x in np.linspace(-0.015, 0.015, 7):
        for y in np.linspace(-0.06, 0.02, 17):
            pts.append([x, y])
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr - np.mean(arr, axis=0)
    rad = math.radians(yaw_deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    return (arr @ rot.T) + np.asarray(center, dtype=np.float64)


def test_align_2d_breaks_180_symmetry() -> None:
    dst = _make_asymmetric_t_points(center=(0.10, -0.15), yaw_deg=0.0)
    for src_deg, expected_dtheta in [(0.0, 0.0), (180.0, 180.0), (-65.0, 65.0), (135.0, -135.0)]:
        src = _make_asymmetric_t_points(center=(-0.20, -0.10), yaw_deg=src_deg)
        res = align_2d_point_sets(src, dst)
        assert res.ok, f"Failed alignment for src_deg={src_deg}"
        # Translation accuracy
        assert abs(res.dx_m - 0.30) < 0.003
        assert abs(res.dy_m - (-0.05)) < 0.003
        # Angular accuracy (wrap difference to [-180, 180])
        ang_err = abs(((res.dtheta_deg - expected_dtheta + 180.0) % 360.0) - 180.0)
        assert ang_err <= 2.0, f"src_deg={src_deg}: got {res.dtheta_deg}, expected {expected_dtheta}"
        assert res.aligned_iou > 0.85, f"Expected high aligned IoU, got {res.aligned_iou}"
        assert res.current_iou < 0.01
    print("[PASS] test_align_2d_breaks_180_symmetry")


def test_compute_push_staging_xy() -> None:
    # Rectangle 12cm wide (x in [-0.06, 0.06]), 4cm deep (y in [-0.02, 0.02]) centered at (0.0, 0.0)
    xs = np.linspace(-0.06, 0.06, 25)
    ys = np.linspace(-0.02, 0.02, 9)
    gx, gy = np.meshgrid(xs, ys)
    rect = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # Push +X by 10cm: rear edge is near -0.06 -> start should be behind -0.06 - finger - margin
    p_start, p_end = compute_push_staging_xy(
        rect, (0.0, 0.0), (0.10, 0.0), finger_half_width_m=0.014, approach_margin_m=0.015
    )
    assert p_start[0] < -0.08, f"Expected staging behind rear edge, got {p_start}"
    assert abs(p_start[1]) < 1e-6
    # Travel from contact to end must equal 0.10m
    assert abs((p_end[0] - (p_start[0] + 0.015)) - 0.10) < 1e-4

    # Push +Y by 5cm: rear edge is near -0.02 -> start should be behind -0.02 - 0.014 - 0.015 = -0.049
    p_start_y, p_end_y = compute_push_staging_xy(
        rect, (0.0, 0.0), (0.0, 0.05), finger_half_width_m=0.014, approach_margin_m=0.015
    )
    assert -0.055 < p_start_y[1] < -0.044, f"Expected Y staging near -0.049, got {p_start_y}"
    assert abs((p_end_y[1] - (p_start_y[1] + 0.015)) - 0.05) < 1e-4
    print("[PASS] test_compute_push_staging_xy")


if __name__ == "__main__":
    test_align_2d_breaks_180_symmetry()
    test_compute_push_staging_xy()
