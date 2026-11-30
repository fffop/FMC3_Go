"""Unit tests for core/moge_plugin.py (0-px ray unprojection, world normal rotation & moge2_antipodal)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.moge_plugin import DenseGeometryReconstruction, points_cv_to_world
from core.vision_tools import VisionToolkit, build_arx_x5_calibrations, project_world_to_pixel


def test_points_cv_to_world_zero_pixel_reprojection_and_normals() -> None:
    """points_cv_to_world keeps exact 0.0-pixel ray alignment and rotates normals into world frame."""
    calibs = build_arx_x5_calibrations({})
    head = calibs["cam_head"]
    H, W = 120, 160
    # Synthetic flat plane at z_cv = 0.80m in OpenCV camera frame
    pts_cv = np.zeros((H, W, 3), dtype=np.float64)
    pts_cv[:, :, 2] = 0.80
    # Normal pointing straight toward camera in OpenCV frame: (0, 0, -1)
    nrm_cv = np.zeros((H, W, 3), dtype=np.float64)
    nrm_cv[:, :, 2] = -1.0

    pts_w, nrm_w, _ = points_cv_to_world(pts_cv, head, normals_cv=nrm_cv, calibrate_table_scale=False)
    assert pts_w.shape == (H, W, 3) and nrm_w is not None and nrm_w.shape == (H, W, 3)
    # Check 0.0-pixel reprojection at sample pixels
    for u, v in ((20, 30), (80, 60), (140, 100)):
        uv_proj = project_world_to_pixel(pts_w[v, u].astype(np.float64), head)
        assert uv_proj is not None
        assert abs(uv_proj[0] - u) < 1e-3 and abs(uv_proj[1] - v) < 1e-3, (u, v, uv_proj)
    # World normal should point toward cam_head (+Z upward component > 0)
    assert float(nrm_w[60, 80, 2]) > 0.3, nrm_w[60, 80]


def test_vision_toolkit_moge2_antipodal_with_native_normals() -> None:
    """VisionToolkit uses native MoGe-2 surface normals and returns method='moge2_antipodal'."""
    calibs = build_arx_x5_calibrations({})
    H, W = 120, 160
    views = {"cam_head": np.zeros((H, W, 3), dtype=np.uint8)}
    pm = np.zeros((H, W, 3), dtype=np.float32)
    nm = np.zeros((H, W, 3), dtype=np.float32)
    pm[:, :, 2] = 0.765
    nm[:, :, 2] = 1.0
    ys, xs = np.mgrid[40:80, 60:100]
    pm[40:80, 60:100, 0] = -0.15 + (xs - 80.0) / 40.0 * 0.032
    pm[40:80, 60:100, 1] = -0.15 + (ys - 60.0) / 40.0 * 0.120
    pm[40:80, 60:100, 2] = 0.775 + (np.abs(xs - 80.0) < 16).astype(np.float32) * 0.045
    # Outward normals along +-X on the left/right flanks of the bar
    nm[40:80, 60:80, 0] = -1.0
    nm[40:80, 60:80, 2] = 0.0
    nm[40:80, 80:100, 0] = 1.0
    nm[40:80, 80:100, 2] = 0.0

    mask = np.zeros((H, W), dtype=bool)
    mask[40:80, 60:100] = True
    rec = DenseGeometryReconstruction(
        point_maps_w={"cam_head": pm},
        normal_maps_w={"cam_head": nm},
        scene_points_w=pm.reshape(-1, 3)[::4],
        metric_scale=1.0,
    )
    vt = VisionToolkit(
        vlm_point_fn=lambda im, pr: '{"point": [500, 500]}',
        segment_fn=lambda im, u, v: mask,
        multiview_fn=lambda v_rgb, c_map: rec,
    )
    res = vt.locate_3d_multiview(views, calibs, "bar")
    assert res.ok and res.method == "moge2_antipodal", res
    assert res.recommended_grasp_yaw_deg is not None and abs(res.recommended_grasp_yaw_deg) <= 15.0, res
    assert res.antipodal_score is not None and res.antipodal_score > 0.85, res


if __name__ == "__main__":
    test_points_cv_to_world_zero_pixel_reprojection_and_normals()
    test_vision_toolkit_moge2_antipodal_with_native_normals()
    print("[PASS] test_moge_plugin: all 2 test groups passed!")
