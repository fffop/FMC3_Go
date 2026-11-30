"""Unit tests for optional SAM2.1-Tiny local segmentation plugin."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.sam_plugin import DEFAULT_SAM2_MODEL_PATH, SAM21Segmenter, build_optional_sam_segmenter
from core.vision_tools import CameraCalibration, VisionToolkit


def test_optional_factory_graceful_disable() -> None:
    assert build_optional_sam_segmenter(enabled=False) is None
    assert build_optional_sam_segmenter(model_path="/nonexistent/sam2_model", enabled=True) is None


def test_sam21_real_gpu_inference_and_pca_grasp() -> None:
    seg = build_optional_sam_segmenter(model_path=DEFAULT_SAM2_MODEL_PATH, enabled=True)
    if seg is None:
        print("test_sam21_real_gpu_inference_and_pca_grasp: SKIPPED (no local model/transformers)")
        return

    # Synthetic RGB scene with an elongated bar rotated 30 deg on a neutral tabletop
    h, w = 480, 640
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    cx, cy = 320.0, 240.0
    theta = math.radians(30.0)
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - cx
    dy = yy - cy
    u_rot = dx * math.cos(theta) + dy * math.sin(theta)
    v_rot = -dx * math.sin(theta) + dy * math.cos(theta)
    gt_mask = (np.abs(u_rot) <= 70.0) & (np.abs(v_rot) <= 18.0)
    img[gt_mask] = [30, 80, 200]

    pred_mask = seg(img, cx, cy)
    assert pred_mask.shape == (h, w)
    assert pred_mask.dtype == bool
    inter = int((pred_mask & gt_mask).sum())
    union = int((pred_mask | gt_mask).sum())
    iou = inter / max(union, 1)
    assert iou > 0.85, f"Expected high IoU on synthetic bar, got {iou:.3f}"
    assert seg.last_iou_score > 0.8

    # End-to-end integration with VisionToolkit.locate_3d
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.0, 0.0, 1.8]
    T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    calib = CameraCalibration(K=K, T_cam_to_world=T, width=w, height=h, convention="opencv")

    vt = VisionToolkit(vlm_point_fn=lambda _im, _q: '{"point": [500, 500]}', segment_fn=seg)
    loc = vt.locate_on_plane(img, query="blue bar", calib=calib, plane_z_w=0.8)
    res = loc.as_dict()
    assert res["ok"] is True, res
    assert res["recommended_grasp_yaw_deg"] is not None, "Expected PCA recommended_grasp_yaw_deg from SAM2.1 plugin"
    assert res["minor_width_m"] is not None and 0.04 < res["minor_width_m"] < 0.14
    assert res["major_length_m"] is not None and 0.20 < res["major_length_m"] < 0.40
    seg.unload()


if __name__ == "__main__":
    test_optional_factory_graceful_disable()
    test_sam21_real_gpu_inference_and_pca_grasp()
    print("ALL SAM2.1 PLUGIN TESTS PASSED!")
