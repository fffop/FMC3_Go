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
) -> np.ndarray:
    """Aligns monocular metric depth scale using background tabletop rays (pure RGB + camera pose).

    Metric monocular models (e.g. Depth-Anything-V2-Metric-Indoor) predict depth up to a
    global multiplicative scale factor `d_cal = scale * d_pred`. Because foreground objects
    on the table are closer than the tabletop (`d_pred` smaller -> `d_geom / d_pred` larger),
    taking the 35th percentile of `d_geom / d_pred` across the tabletop grid robustly locks
    onto the unobstructed tabletop plane without any simulator depth.
    """
    H, W = depth_map.shape[:2]
    us = np.linspace(0.15 * (W - 1), 0.85 * (W - 1), 16)
    vs = np.linspace(0.22 * (H - 1), 0.75 * (H - 1), 12)
    R_w2c = calib.T_cam_to_world[:3, :3].T
    t_c = calib.T_cam_to_world[:3, 3]

    ratios: list[float] = []
    for v in vs:
        vi = int(round(v))
        for u in us:
            ui = int(round(u))
            d_pred = float(depth_map[vi, ui])
            if not np.isfinite(d_pred) or d_pred <= 1e-3 or d_pred > 50.0:
                continue
            p_w = ray_plane_intersect_world(float(u), float(v), calib, plane_z_w=table_z_w)
            if p_w is None:
                continue
            p_cam = R_w2c @ (p_w - t_c)
            d_geom = float(-p_cam[2]) if calib.convention == "usd" else float(p_cam[2])
            if 0.1 < d_geom < 3.0:
                ratios.append(d_geom / d_pred)

    if len(ratios) < 12:
        return depth_map
    # Use the 20th percentile of d_geom/d_pred to stay locked onto the unobstructed
    # background tabletop even when foreground robot arms occupy a large part of the frame.
    scale = float(np.clip(np.percentile(ratios, 20), 0.05, 5.0))
    return np.clip(depth_map * scale, 0.05, 5.0).astype(np.float32)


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
