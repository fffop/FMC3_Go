"""MoGe-2 Metric 3D Geometry & Surface Normal Plugin (Pure-RGB, Zero Simulator Depth).

Uses Microsoft `Ruicheng/moge-2-vitl-normal` with exact known camera `fov_x` (derived from
public ARX X5 pinhole intrinsics `K`) and rigid tabletop scale verification to produce:
  - `point_maps_w["cam_head"]`: (H, W, 3) float32 metric world coordinates (0.0-px ray error)
  - `normal_maps_w["cam_head"]`: (H, W, 3) float32 world-frame outward surface normals
  - `scene_points_w`: (N, 3) float32 workspace point cloud for 3D parallel-jaw collision checks

Per-observation caching ensures parallel `locate_3d` calls in the same turn share 1 forward pass.
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from core.mono_depth_plugin import calibrate_mono_depth_to_table
from core.pose_math import DEFAULT_GEOMETRY
from core.vision_tools import CameraCalibration

DEFAULT_MOGE_MODEL_ID = "Ruicheng/moge-2-vitl-normal"
POLICY_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MOGE_DIR = POLICY_ROOT / "weights" / "moge-2-vitl-normal"

# OpenCV (+X right, +Y down, +Z forward) <-> USD/OpenGL (+X right, +Y up, -Z forward)
_USD_TO_CV_R = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass
class DenseGeometryReconstruction:
    """Metric world-frame 3D point maps, surface normals, and scene cloud from pure RGB."""

    point_maps_w: dict[str, np.ndarray]   # cam_name -> (H, W, 3) float32 world meters
    normal_maps_w: dict[str, np.ndarray]  # cam_name -> (H, W, 3) float32 unit world normals
    scene_points_w: np.ndarray            # (N, 3) float32 workspace scene cloud
    metric_scale: float
    cam_align_err_m: float = 0.0


def _fov_x_deg_from_calib(calib: CameraCalibration) -> float:
    fx = float(np.asarray(calib.K, dtype=np.float64).reshape(3, 3)[0, 0])
    w = float(calib.width)
    return float(2.0 * math.degrees(math.atan2(0.5 * w, max(fx, 1e-6))))


def points_cv_to_world(
    points_cv: np.ndarray,
    calib: CameraCalibration,
    normals_cv: np.ndarray | None = None,
    table_z_w: float = DEFAULT_GEOMETRY.table_z_w,
    calibrate_table_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Transforms OpenCV-frame metric 3D point map (+ optional normals) into RoboDojo world frame.

    Optionally verifies/refines metric scale against `table_z_w` while keeping points
    strictly on exact `calib.K` pinhole rays (0.0-pixel reprojection error).
    """
    pts = np.asarray(points_cv, dtype=np.float64)
    H, W = pts.shape[:2]
    z_cv = pts[:, :, 2]

    T_c2w = np.asarray(calib.T_cam_to_world, dtype=np.float64).reshape(4, 4)
    R_c2w_cv = T_c2w[:3, :3] @ _USD_TO_CV_R if calib.convention == "usd" else T_c2w[:3, :3]

    nrm_w: np.ndarray | None = None
    up_mask: np.ndarray | None = None
    if normals_cv is not None:
        n_arr = np.asarray(normals_cv, dtype=np.float64).reshape(-1, 3)
        n_rot = n_arr @ R_c2w_cv.T
        norms = np.linalg.norm(n_rot, axis=1, keepdims=True)
        n_rot = np.divide(n_rot, np.maximum(norms, 1e-9))
        nrm_w = n_rot.reshape(H, W, 3).astype(np.float32)
        up_mask = np.isfinite(nrm_w[:, :, 2]) & (nrm_w[:, :, 2] > 0.88)

    scale = 1.0
    z_use = z_cv
    if calibrate_table_scale:
        z_cal = calibrate_mono_depth_to_table(
            z_cv, calib, table_z_w=table_z_w, valid_mask=up_mask
        ).astype(np.float64)
        valid = np.isfinite(z_cv) & (z_cv > 0.05) & (z_cv < 5.0) & np.isfinite(z_cal) & (z_cal > 0.05)
        if int(np.count_nonzero(valid)) >= 50:
            s_est = float(np.median(z_cal[valid] / z_cv[valid]))
            if np.isfinite(s_est) and 0.25 <= s_est <= 4.0:
                scale = s_est
                z_use = z_cal

    # Unproject aligned depth strictly through exact calib.K so reprojection error is identically 0 px
    K = np.asarray(calib.K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z_m = np.clip(z_use, 0.02, 5.0)
    x_m = (us - cx) / fx * z_m
    y_m = (vs - cy) / fy * z_m
    p_cv = np.stack([x_m, y_m, z_m], axis=-1)

    pts_w = (p_cv.reshape(-1, 3) @ R_c2w_cv.T + T_c2w[:3, 3]).reshape(H, W, 3).astype(np.float32)

    return pts_w, nrm_w, scale


class MoGe2GeometryEstimator:
    """Lazy-loaded local MoGe-2-ViT-L-Normal estimator with per-observation caching."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        resolution_level: int = 9,
    ) -> None:
        if model_id is None:
            env_id = os.environ.get("KEYPOSE_MOGE_MODEL_ID", "").strip()
            if env_id:
                model_id = env_id
            elif (LOCAL_MOGE_DIR / "model.pt").exists():
                model_id = str(LOCAL_MOGE_DIR / "model.pt")
            else:
                model_id = DEFAULT_MOGE_MODEL_ID
        self.model_id = model_id
        self.device = device
        self.resolution_level = int(resolution_level)
        self._model: Any = None
        self._loaded_device: str | None = None
        self._cache_key: str | None = None
        self._cache_val: DenseGeometryReconstruction | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from moge.model.v2 import MoGeModel

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = MoGeModel.from_pretrained(self.model_id).to(dev)
        model.eval()
        self._model = model
        self._loaded_device = dev

    @staticmethod
    def _make_cache_key(head_rgb: np.ndarray, calib: CameraCalibration) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(np.asarray(head_rgb, dtype=np.uint8)[::24, ::24, :].tobytes())
        h.update(np.round(calib.T_cam_to_world, 4).tobytes())
        return h.hexdigest()

    def reconstruct(
        self,
        views_rgb: Mapping[str, np.ndarray],
        calibs: Mapping[str, CameraCalibration],
        max_scene_points: int = 24000,
    ) -> DenseGeometryReconstruction | None:
        """Estimates sharp metric 3D point map + surface normals from pure RGB."""
        if "cam_head" not in views_rgb or "cam_head" not in calibs:
            return None
        head_rgb = np.asarray(views_rgb["cam_head"], dtype=np.uint8)
        head_calib = calibs["cam_head"]
        key = self._make_cache_key(head_rgb, head_calib)
        if self._cache_key == key and self._cache_val is not None:
            return self._cache_val

        self._ensure_loaded()
        import torch

        img_t = torch.from_numpy(head_rgb).permute(2, 0, 1).float().div(255.0).to(self._loaded_device)
        fov_x = _fov_x_deg_from_calib(head_calib)
        use_fp16 = bool(self._loaded_device is not None and self._loaded_device.startswith("cuda"))
        with torch.inference_mode():
            out = self._model.infer(
                img_t,
                resolution_level=self.resolution_level,
                force_projection=True,
                apply_mask=True,
                fov_x=fov_x,
                use_fp16=use_fp16,
            )

        pts_cv = out["points"].float().cpu().numpy()  # (H, W, 3)
        nrm_cv = out["normal"].float().cpu().numpy() if "normal" in out and out["normal"] is not None else None
        mask_ok = out["mask"].bool().cpu().numpy() if "mask" in out and out["mask"] is not None else np.isfinite(pts_cv[:, :, 2])

        pts_w, nrm_w, scale = points_cv_to_world(
            pts_cv, head_calib, normals_cv=nrm_cv, table_z_w=DEFAULT_GEOMETRY.table_z_w, calibrate_table_scale=True
        )

        # Build workspace scene cloud for 3D parallel-jaw collision checks
        x_lo, x_hi = DEFAULT_GEOMETRY.workspace_x_bounds
        y_lo, y_hi = DEFAULT_GEOMETRY.workspace_y_bounds
        z_lo, z_hi = DEFAULT_GEOMETRY.workspace_z_bounds
        valid = (
            mask_ok
            & np.all(np.isfinite(pts_w), axis=2)
            & (pts_w[:, :, 2] >= z_lo)
            & (pts_w[:, :, 2] <= z_hi)
            & (pts_w[:, :, 0] >= x_lo)
            & (pts_w[:, :, 0] <= x_hi)
            & (pts_w[:, :, 1] >= y_lo)
            & (pts_w[:, :, 1] <= y_hi)
        )
        pts_valid = pts_w[valid]
        if len(pts_valid) > max_scene_points:
            stride = max(1, len(pts_valid) // max_scene_points)
            pts_valid = pts_valid[::stride]

        rec = DenseGeometryReconstruction(
            point_maps_w={"cam_head": pts_w},
            normal_maps_w={"cam_head": nrm_w} if nrm_w is not None else {},
            scene_points_w=pts_valid.astype(np.float32),
            metric_scale=scale,
            cam_align_err_m=0.0,
        )
        self._cache_key = key
        self._cache_val = rec
        return rec


def build_optional_moge_estimator() -> MoGe2GeometryEstimator | None:
    """Returns a MoGe2GeometryEstimator unless disabled via KEYPOSE_ENABLE_MOGE=0."""
    if os.environ.get("KEYPOSE_ENABLE_MOGE", "1").strip() in ("0", "false", "False", "no"):
        return None
    try:
        import torch  # noqa: F401
        from moge.model.v2 import MoGeModel  # noqa: F401
    except Exception:
        return None
    return MoGe2GeometryEstimator()
