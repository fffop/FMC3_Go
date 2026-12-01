"""Optional pure-RGB monocular metric depth plugin for Module 3 (zero simulator depth).

Uses `Depth-Anything-V2-Metric-Indoor-Small-hf` via HuggingFace `transformers`
(`local_files_only=True`, CUDA) to estimate a per-pixel metric depth map from
RGB alone, with optional pure-RGB tabletop scale self-calibration using the
public workspace plane height (`z=0.765m`) and camera calibration.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from core.vision_tools import CameraCalibration, ray_plane_intersect_world

MONO_DEPTH_HF_REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
MONO_DEPTH_HF_REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"
_POLICY_WEIGHTS_MONO = (
    Path(__file__).resolve().parents[1] / "weights" / "depth-anything-v2-metric-indoor-small-hf"
)
DEFAULT_MONO_DEPTH_MODEL_PATH = (
    "/home/fmc3-1/workspace/RoboDojo/.cache/hf_models/depth-anything-v2-metric-indoor-small-hf"
)


def _resolve_mono_depth_source(model_path: str | None) -> tuple[str, bool, str | None]:
    """Returns (source_path_or_repo, local_files_only, revision)."""
    if model_path:
        return (str(model_path), True, None)
    env_p = os.environ.get("KEYPOSE_MONO_DEPTH_MODEL_PATH", "").strip()
    if env_p:
        return (env_p, Path(env_p).exists(), None if Path(env_p).exists() else MONO_DEPTH_HF_REVISION)
    if _POLICY_WEIGHTS_MONO.exists():
        return (str(_POLICY_WEIGHTS_MONO), True, None)
    if Path(DEFAULT_MONO_DEPTH_MODEL_PATH).exists():
        return (DEFAULT_MONO_DEPTH_MODEL_PATH, True, None)
    return (MONO_DEPTH_HF_REPO, False, MONO_DEPTH_HF_REVISION)


def calibrate_mono_depth_to_table(
    depth_map: np.ndarray,
    calib: CameraCalibration,
    table_z_w: float = 0.765,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Aligns monocular metric depth to the tabletop plane via RANSAC affine fit (pure RGB + camera pose).

    Fits `d_cal = a * d_pred + b` against exact pinhole ray-plane intersections with `z_w = table_z_w`
    over the full image (no hardcoded pixel crops or percentile hacks). Dominant tabletop pixels form
    the largest RANSAC consensus set, automatically rejecting foreground objects, robot arms, and
    background walls/floor as outliers. Optional `valid_mask` (e.g. upward surface normals) further
    focuses candidate sampling on horizontal surfaces.
    """
    d_in = np.asarray(depth_map, dtype=np.float64)
    H, W = d_in.shape[:2]
    stride = max(1, min(H, W) // 48)
    vs_1d = np.arange(0, H, stride, dtype=np.int64)
    us_1d = np.arange(0, W, stride, dtype=np.int64)
    uu, vv = np.meshgrid(us_1d, vs_1d)
    u_flat = uu.reshape(-1).astype(np.float64)
    v_flat = vv.reshape(-1).astype(np.float64)
    d_pred_all = d_in[vv.reshape(-1), uu.reshape(-1)]

    K = np.asarray(calib.K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    T_c2w = np.asarray(calib.T_cam_to_world, dtype=np.float64).reshape(4, 4)
    R_c2w = T_c2w[:3, :3]
    t_c = T_c2w[:3, 3]
    if calib.convention == "usd":
        R_c2w_cv = R_c2w @ np.diag([1.0, -1.0, -1.0])
    else:
        R_c2w_cv = R_c2w

    # OpenCV camera rays [ (u-cx)/fx, (v-cy)/fy, 1.0 ] -> ray parameter t equals OpenCV depth z_geom
    dir_cv = np.stack([(u_flat - cx) / fx, (v_flat - cy) / fy, np.ones_like(u_flat)], axis=-1)
    dir_w_z = dir_cv @ R_c2w_cv[2, :]
    dz_plane = float(table_z_w) - float(t_c[2])

    valid_ray = np.abs(dir_w_z) > 1e-6
    d_geom_all = np.full_like(d_pred_all, np.nan, dtype=np.float64)
    d_geom_all[valid_ray] = dz_plane / dir_w_z[valid_ray]

    base_ok = (
        np.isfinite(d_pred_all)
        & (d_pred_all > 0.05)
        & (d_pred_all < 50.0)
        & np.isfinite(d_geom_all)
        & (d_geom_all > 0.10)
        & (d_geom_all < 3.0)
    )
    ok = base_ok
    if valid_mask is not None and valid_mask.shape[:2] == (H, W):
        mask_ok = base_ok & np.asarray(valid_mask, dtype=bool)[vv.reshape(-1), uu.reshape(-1)]
        if int(np.count_nonzero(mask_ok)) >= 20:
            ok = mask_ok

    d_p = d_pred_all[ok]
    d_g = d_geom_all[ok]
    n_pts = int(d_p.size)
    if n_pts < 12:
        return depth_map

    # Deterministic RANSAC for affine model d_g = a * d_p + b (with 1-DOF scale fallback)
    rng = np.random.default_rng(0)
    inlier_thresh = 0.012
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = -1
    best_med_err = float("inf")

    # 1) 2-point affine hypotheses
    n_iters = min(250, max(60, n_pts))
    idx_i = rng.integers(0, n_pts, size=n_iters)
    idx_j = rng.integers(0, n_pts, size=n_iters)
    for i, j in zip(idx_i, idx_j):
        if i == j:
            continue
        dp_diff = float(d_p[j] - d_p[i])
        if abs(dp_diff) < 0.03:
            continue
        a_cand = float(d_g[j] - d_g[i]) / dp_diff
        b_cand = float(d_g[i]) - a_cand * float(d_p[i])
        if not (0.05 <= a_cand <= 5.0 and -0.5 <= b_cand <= 0.5):
            continue
        err = np.abs(a_cand * d_p + b_cand - d_g)
        inl = err < inlier_thresh
        cnt = int(np.count_nonzero(inl))
        if cnt > best_count or (cnt == best_count and cnt > 0 and float(np.median(err[inl])) < best_med_err):
            best_count = cnt
            best_inliers = inl
            best_med_err = float(np.median(err[inl])) if cnt > 0 else float("inf")

    # 2) Pure-scale 1-point hypotheses (handles near-constant-depth top-down views)
    idx_s = rng.integers(0, n_pts, size=min(80, n_pts))
    for i in idx_s:
        a_cand = float(d_g[i] / d_p[i])
        if not (0.05 <= a_cand <= 5.0):
            continue
        err = np.abs(a_cand * d_p - d_g)
        inl = err < inlier_thresh
        cnt = int(np.count_nonzero(inl))
        if cnt > best_count or (cnt == best_count and cnt > 0 and float(np.median(err[inl])) < best_med_err):
            best_count = cnt
            best_inliers = inl
            best_med_err = float(np.median(err[inl])) if cnt > 0 else float("inf")

    if best_count < max(10, int(0.05 * n_pts)):
        return depth_map

    # Least-squares refit on RANSAC inliers
    dp_in = d_p[best_inliers]
    dg_in = d_g[best_inliers]
    if float(np.ptp(dp_in)) > 0.03:
        a_fit, b_fit = np.polyfit(dp_in, dg_in, 1)
        a_fit, b_fit = float(a_fit), float(b_fit)
        if not (0.05 <= a_fit <= 5.0 and -0.5 <= b_fit <= 0.5):
            a_fit = float(np.clip(np.median(dg_in / dp_in), 0.05, 5.0))
            b_fit = 0.0
    else:
        a_fit = float(np.clip(np.median(dg_in / dp_in), 0.05, 5.0))
        b_fit = 0.0

    d_cal = np.where(np.isfinite(d_in), np.clip(a_fit * d_in + b_fit, 0.05, 5.0), np.nan)
    return d_cal.astype(np.float32)


class MonoDepthEstimator:
    """Pure-RGB metric monocular depth estimator backed by Transformers AutoModelForDepthEstimation."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        table_z_w: float = 0.765,
        calibrate_table: bool = True,
    ) -> None:
        src, local_only, rev = _resolve_mono_depth_source(model_path)
        self.model_path = src
        self.local_files_only = local_only
        self.revision = rev
        self.device_override = device
        self.table_z_w = float(table_z_w)
        self.calibrate_table = bool(calibrate_table)
        self._device: str | None = None
        self._processor: Any = None
        self._model: Any = None
        self._cache_key: tuple[tuple[int, ...], int] | None = None
        self._cache_depth: np.ndarray | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if self.local_files_only and not Path(self.model_path).exists():
            raise FileNotFoundError(f"Mono depth model path not found: {self.model_path}")
        dev = self.device_override or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = dev
        kw: dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.revision:
            kw["revision"] = self.revision
        self._processor = AutoImageProcessor.from_pretrained(self.model_path, **kw)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_path, **kw).to(dev).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._device = None
        self._cache_key = None
        self._cache_depth = None

    def __call__(self, img_rgb: np.ndarray, calib: CameraCalibration | None = None) -> np.ndarray:
        """Estimates metric depth (H, W) float32 in meters from pure RGB."""
        import torch
        from PIL import Image

        arr = np.asarray(img_rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {arr.shape}")

        # Fast same-frame cache (avoids redundant inference when locating multiple objects on one frame)
        sample_hash = hash(arr[::16, ::16, :].tobytes())
        key = (arr.shape, sample_hash)
        if self._cache_key == key and self._cache_depth is not None:
            raw_depth = self._cache_depth
        else:
            self._ensure_loaded()
            assert self._device is not None
            H, W = arr.shape[:2]
            pil_img = Image.fromarray(arr)
            inputs = self._processor(images=pil_img, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                out = self._model(**inputs)
            pred = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1),
                size=(H, W),
                mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy().astype(np.float32)
            self._cache_key = key
            self._cache_depth = pred
            raw_depth = pred

        if self.calibrate_table and calib is not None:
            return calibrate_mono_depth_to_table(raw_depth, calib, table_z_w=self.table_z_w)
        return raw_depth


def build_optional_mono_depth_estimator(
    model_path: str | None = None,
    enabled: bool = True,
    device: str | None = None,
) -> MonoDepthEstimator | None:
    """Returns a lazy MonoDepthEstimator if enabled and dependencies are available, else None."""
    if not enabled:
        return None
    env_flag = os.environ.get("KEYPOSE_ENABLE_MONO_DEPTH", "1").strip().lower()
    if env_flag in ("0", "false", "no", "off"):
        return None
    src, local_only, _ = _resolve_mono_depth_source(model_path)
    if local_only and not Path(src).exists():
        return None
    try:
        import torch  # noqa: F401
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: F401
    except Exception:
        return None
    return MonoDepthEstimator(model_path=model_path, device=device)
