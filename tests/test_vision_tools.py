"""Offline unit tests for Module 3: core/vision_tools.py (synthetic cameras, zero RoboDojo rollouts)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.vision_tools import (
    CameraCalibration,
    VisionToolkit,
    annotate_grid_rgb,
    crop_zoom_rgb,
    encode_rgb_jpeg_data_url,
    parse_norm_point_json,
    ray_plane_intersect_world,
    triangulate_two_views_world,
)


def _make_look_at_usd_T(cam_pos: np.ndarray, look_at: np.ndarray) -> np.ndarray:
    """Builds a 4x4 USD camera-to-world matrix (+X right, +Y up, -Z forward)."""
    fwd = look_at - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    z_axis = -fwd  # USD camera looks along -Z
    up_ref = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(fwd, up_ref)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = cam_pos
    return T


def _project_world_to_pixel_usd(p_w: np.ndarray, calib: CameraCalibration) -> tuple[float, float]:
    T_w2c = np.linalg.inv(calib.T_cam_to_world)
    p_c = T_w2c[:3, :3] @ p_w + T_w2c[:3, 3]
    assert p_c[2] < 0.0, "Point must be in front of USD camera (-Z)"
    d = -p_c[2]
    fx, fy, cx, cy = calib.K[0, 0], calib.K[1, 1], calib.K[0, 2], calib.K[1, 2]
    u = (p_c[0] / d) * fx + cx
    v = (-p_c[1] / d) * fy + cy
    return float(u), float(v)


def test_ray_plane_intersection_exact() -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T = _make_look_at_usd_T(np.array([0.0, -0.55, 1.35]), np.array([0.0, -0.05, 0.765]))
    calib = CameraCalibration(K=K, T_cam_to_world=T, width=640, height=480, convention="usd")

    p_true = np.array([0.12, -0.08, 0.765])
    u, v = _project_world_to_pixel_usd(p_true, calib)
    p_est = ray_plane_intersect_world(u, v, calib, plane_z_w=0.765)
    assert p_est is not None
    assert np.linalg.norm(p_est - p_true) < 1e-6, f"err={np.linalg.norm(p_est - p_true)}"


def test_two_view_triangulation_elevated_3d_point() -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    c1 = CameraCalibration(K=K, T_cam_to_world=_make_look_at_usd_T(np.array([-0.25, -0.55, 1.35]), np.array([0.0, -0.05, 0.85])), width=640, height=480)
    c2 = CameraCalibration(K=K, T_cam_to_world=_make_look_at_usd_T(np.array([0.25, -0.50, 1.20]), np.array([0.0, -0.05, 0.85])), width=640, height=480)

    # Arbitrary elevated 3D point (z=0.93m, NOT on the tabletop!)
    p_true = np.array([0.07, -0.11, 0.93])
    u1, v1 = _project_world_to_pixel_usd(p_true, c1)
    u2, v2 = _project_world_to_pixel_usd(p_true, c2)
    p_est, sep = triangulate_two_views_world(u1, v1, c1, u2, v2, c2)
    assert p_est is not None
    assert sep < 1e-6 and np.linalg.norm(p_est - p_true) < 1e-6


def test_crop_grid_encode_and_toolkit() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:200, 300:400, 1] = 200  # green patch
    cropped = crop_zoom_rgb(img, (200, 450, 450, 650), out_size=(256, 256))
    assert cropped.shape == (256, 256, 3) and cropped[:, :, 1].mean() > 50

    gridded = annotate_grid_rgb(img, step_norm=200)
    assert gridded.shape == img.shape and not np.array_equal(gridded, img)

    from core.vision_tools import render_axis_and_tcp_overlay_rgb
    K0 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T0 = _make_look_at_usd_T(np.array([0.0, -0.55, 1.35]), np.array([0.0, -0.05, 0.765]))
    c0 = CameraCalibration(K=K0, T_cam_to_world=T0, width=640, height=480)
    overlaid = render_axis_and_tcp_overlay_rgb(
        img, c0, left_tcp_w=np.array([-0.15, -0.10, 0.85]), right_tcp_w=np.array([0.15, -0.10, 0.85])
    )
    assert overlaid.shape == img.shape and not np.array_equal(overlaid, img)

    url = encode_rgb_jpeg_data_url(img)
    assert url.startswith("data:image/jpeg;base64,")
    assert parse_norm_point_json('Here is the point: {"point": [420, 615]}') == (420, 615)

    # End-to-end VisionToolkit with mock VLM callback
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T = _make_look_at_usd_T(np.array([0.0, -0.55, 1.35]), np.array([0.0, -0.05, 0.765]))
    calib = CameraCalibration(K=K, T_cam_to_world=T, width=640, height=480)
    tk = VisionToolkit(vlm_point_fn=lambda im, pr: '{"point": [500, 500]}')
    res = tk.locate_on_plane(img, "target object", calib=calib, plane_z_w=0.765)
    assert res.ok and res.xyz_world is not None
    assert math.isclose(res.xyz_world[2], 0.765, abs_tol=1e-4)

    # Test metric world-space PCA on a synthetic rotated elongated mask (length=16cm, width=3cm, yaw=30 deg)
    from core.vision_tools import extract_mask_grasp_geometry
    mask = np.zeros((480, 640), dtype=bool)
    yaw_rad = math.radians(30.0)
    c_w = np.array([0.05, -0.10, 0.765])
    e1 = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
    e2 = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0])
    for s1 in np.linspace(-0.08, 0.08, 35):
        for s2 in np.linspace(-0.015, 0.015, 11):
            u, v = _project_world_to_pixel_usd(c_w + s1 * e1 + s2 * e2, calib)
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < 640 and 0 <= vi < 480:
                mask[vi, ui] = True
    geom = extract_mask_grasp_geometry(mask, calib, plane_z_w=0.765)
    assert geom is not None
    assert abs(geom["major_axis_yaw_deg"] - 30.0) < 1.5, geom
    # Fingers (flange +y) at recommended_grasp_yaw_deg must align with minor axis e2 (orthogonal to major axis e1)
    from core.pose_math import quat_to_rotmat, relative_euler_to_flange_quat
    R_grasp = quat_to_rotmat(relative_euler_to_flange_quat(0.0, 0.0, geom["recommended_grasp_yaw_deg"]))
    finger_axis_w = R_grasp[:, 1]
    assert abs(float(np.dot(finger_axis_w, e1))) < 0.03, (geom, finger_axis_w)
    assert abs(float(np.dot(finger_axis_w, e2))) > 0.99, (geom, finger_axis_w)
    assert abs(geom["minor_width_m"] - 0.03) < 0.005, geom
    assert abs(geom["major_length_m"] - 0.16) < 0.01, geom


def test_two_view_outlier_rejection_and_mono_depth_fk_calibs() -> None:
    from core.mono_depth_plugin import calibrate_mono_depth_to_table
    from core.vision_tools import build_arx_x5_calibrations, ray_plane_intersect_world

    # 1. Two-view triangulation rejects large ray separation outliers
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    c1 = CameraCalibration(K=K, T_cam_to_world=_make_look_at_usd_T(np.array([0.0, -0.55, 1.35]), np.array([0.0, -0.05, 0.765])), width=640, height=480)
    c2 = CameraCalibration(K=K, T_cam_to_world=_make_look_at_usd_T(np.array([-0.25, -0.20, 1.05]), np.array([0.0, -0.05, 0.80])), width=640, height=480)
    calls = iter(['{"point": [200, 200]}', '{"point": [850, 850]}'])
    tk = VisionToolkit(vlm_point_fn=lambda im, pr: next(calls))
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    bad = tk.locate_two_views(img, c1, img, c2, "mismatched")
    assert not bad.ok, bad

    # 2. Dynamic FK wrist extrinsics update when ee_pose moves
    obs_a = {
        "vision": {"cam_head": {"color": img}, "cam_left_wrist": {"color": img}},
        "state": {"left_ee_pose": np.array([-0.20, -0.20, 0.95, 0.5, -0.5, 0.5, 0.5])},
    }
    obs_b = {
        "vision": {"cam_head": {"color": img}, "cam_left_wrist": {"color": img}},
        "state": {"left_ee_pose": np.array([-0.05, -0.10, 0.88, 0.5, -0.5, 0.5, 0.5])},
    }
    ca = build_arx_x5_calibrations(obs_a)
    cb = build_arx_x5_calibrations(obs_b)
    dp = cb["cam_left_wrist"].T_cam_to_world[:3, 3] - ca["cam_left_wrist"].T_cam_to_world[:3, 3]
    assert np.allclose(dp, np.array([0.15, 0.10, -0.07]), atol=1e-9), dp

    # 3. Tabletop mono-depth scale calibration stays accurate even with 35% foreground arm occlusion
    head_c = ca["cam_head"]
    R_w2c = head_c.T_cam_to_world[:3, :3].T
    t_c = head_c.T_cam_to_world[:3, 3]
    true_scale = 1.75
    raw_pred = np.ones((480, 640), dtype=np.float32)
    for vi in range(0, 480, 4):
        for ui in range(0, 640, 4):
            p_w = ray_plane_intersect_world(float(ui), float(vi), head_c, plane_z_w=0.765)
            if p_w is not None:
                d_geom = float(-(R_w2c @ (p_w - t_c))[2])
                raw_pred[vi : vi + 4, ui : ui + 4] = d_geom / true_scale
    # Occlude 35% of frame with closer foreground arm (half distance)
    raw_pred[:, :224] *= 0.5
    cal = calibrate_mono_depth_to_table(raw_pred, head_c, table_z_w=0.765)
    # Unoccluded center tabletop pixel should match true geometric depth within 1.5%
    p_mid = ray_plane_intersect_world(400.0, 240.0, head_c, plane_z_w=0.765)
    assert p_mid is not None
    d_true = float(-(R_w2c @ (p_mid - t_c))[2])
    assert abs(float(cal[240, 400]) - d_true) / d_true < 0.015, (cal[240, 400], d_true)


def test_moka_locate_targets_overlay_renders_markers() -> None:
    """render_located_targets_overlay_rgb draws visible crosshairs, labels, and grasp-jaw axes."""
    from core.vision_tools import build_arx_x5_calibrations, render_located_targets_overlay_rgb

    calibs = build_arx_x5_calibrations({})
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    targets = [
        {
            "query": "yellow cup",
            "xyz_world": [-0.15, -0.15, 0.85],
            "point_norm_yx": [500, 400],
            "recommended_grasp_yaw_deg": 35.0,
        },
        {
            "query": "red block",
            "xyz_world": [0.10, -0.10, 0.79],
            "point_norm_yx": [520, 600],
            "recommended_grasp_yaw_deg": -20.0,
        },
    ]
    out = render_located_targets_overlay_rgb(blank, calibs["cam_head"], targets)
    assert out.shape == blank.shape and out.dtype == np.uint8
    assert int(np.count_nonzero(out)) > 500


if __name__ == "__main__":
    test_ray_plane_intersection_exact()
    test_two_view_triangulation_elevated_3d_point()
    test_crop_grid_encode_and_toolkit()
    test_two_view_outlier_rejection_and_mono_depth_fk_calibs()
    test_moka_locate_targets_overlay_renders_markers()
    print("[PASS] test_vision_tools: all 5 test groups passed!")
