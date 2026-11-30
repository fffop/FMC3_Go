"""Unit tests for core/vggt_plugin.py (Sim(3) FK alignment & multiview VisionToolkit integration)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.vggt_plugin import MultiViewReconstruction, _USD_TO_CV_R, compute_sim3_from_camera_poses
from core.vision_tools import VisionToolkit, build_arx_x5_calibrations


def test_sim3_camera_pose_alignment_exact() -> None:
    """Closed-form Sim(3) recovers exact arbitrary (s, R, t) from 3 calibrated ARX X5 camera poses."""
    obs = {
        "state": {
            "left_ee_pose": np.array([-0.25, -0.25, 0.95, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
            "right_ee_pose": np.array([0.25, -0.25, 0.95, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
        },
    }
    calibs_dict = build_arx_x5_calibrations(obs)
    calibs = [calibs_dict["cam_head"], calibs_dict["cam_left_wrist"], calibs_dict["cam_right_wrist"]]

    # Ground-truth Sim(3) transforming VGGT-world -> RoboDojo world: p_w = s_gt * R_gt @ p_v + t_gt
    s_gt = 2.65
    ang = math.radians(37.0)
    R_gt = np.array([
        [math.cos(ang), -math.sin(ang), 0.0],
        [math.sin(ang), math.cos(ang), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    t_gt = np.array([0.12, -0.35, 0.88], dtype=np.float64)

    # Synthesize VGGT OpenCV world-to-camera extrinsics (inverse of T_gt)
    vggt_extri = np.zeros((3, 3, 4), dtype=np.float64)
    for i, c in enumerate(calibs):
        T_w = c.T_cam_to_world
        R_c2w_cv = T_w[:3, :3] @ _USD_TO_CV_R
        c_w = T_w[:3, 3]
        R_c2w_v = R_gt.T @ R_c2w_cv
        c_v = (R_gt.T @ (c_w - t_gt)) / s_gt
        R_wc_v = R_c2w_v.T
        t_wc_v = -R_wc_v @ c_v
        vggt_extri[i, :3, :3] = R_wc_v
        vggt_extri[i, :3, 3] = t_wc_v

    s_est, R_est, t_est, err_m = compute_sim3_from_camera_poses(vggt_extri, calibs)
    assert abs(s_est - s_gt) < 1e-6, (s_est, s_gt)
    assert float(np.max(np.abs(R_est - R_gt))) < 1e-6
    assert float(np.max(np.abs(t_est - t_gt))) < 1e-6
    assert err_m < 1e-6, err_m


def test_vision_toolkit_locate_3d_multiview_antipodal() -> None:
    """VisionToolkit.locate_3d_multiview fuses point maps + runs physical antipodal grasp synthesis."""
    obs = {
        "state": {
            "left_ee_pose": np.array([-0.25, -0.25, 0.95, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
            "right_ee_pose": np.array([0.25, -0.25, 0.95, 0.5, -0.5, 0.5, 0.5], dtype=np.float64),
        },
    }
    calibs = build_arx_x5_calibrations(obs)
    H, W = 120, 160
    views = {
        "cam_head": np.zeros((H, W, 3), dtype=np.uint8),
        "cam_left_wrist": np.zeros((H, W, 3), dtype=np.uint8),
    }

    # Build a synthetic point map where pixels [40:80, 60:100] lie on a 3cm x 12cm bar along Y
    pm = np.zeros((H, W, 3), dtype=np.float32)
    pm[:, :, 2] = 0.765
    ys, xs = np.mgrid[40:80, 60:100]
    pm[40:80, 60:100, 0] = -0.15 + (xs - 80.0) / 40.0 * 0.032
    pm[40:80, 60:100, 1] = -0.15 + (ys - 60.0) / 40.0 * 0.120
    pm[40:80, 60:100, 2] = 0.775 + (np.abs(xs - 80.0) < 16).astype(np.float32) * 0.045

    mask = np.zeros((H, W), dtype=bool)
    mask[40:80, 60:100] = True

    rec = MultiViewReconstruction(
        point_maps_w={"cam_head": pm},
        conf_maps={"cam_head": np.ones((H, W), dtype=np.float32)},
        scene_points_w=pm.reshape(-1, 3)[::4],
        sim3_scale=1.0,
        cam_align_err_m=0.002,
    )
    vt = VisionToolkit(
        vlm_point_fn=lambda im, pr: '{"point": [500, 500]}',
        segment_fn=lambda im, u, v: mask,
        multiview_fn=lambda v_rgb, c_map: rec,
    )
    res = vt.locate_3d_multiview(views, calibs, "bar")
    assert res.ok and res.method == "vggt_multiview_antipodal", res
    assert res.xyz_world is not None and abs(res.xyz_world[0] - (-0.15)) < 0.015
    assert res.recommended_grasp_yaw_deg is not None and abs(res.recommended_grasp_yaw_deg) <= 15.0, res
    assert res.contact_left_w is not None and res.contact_right_w is not None
    assert res.collision_free is True


if __name__ == "__main__":
    test_sim3_camera_pose_alignment_exact()
    test_vision_toolkit_locate_3d_multiview_antipodal()
    print("[PASS] test_vggt_plugin: all 2 test groups passed!")
