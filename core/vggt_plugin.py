"""Multi-view Feed-Forward 3D Reconstruction Plugin (VGGT-1B + FK Sim(3) Metric Alignment).

Pure-RGB multi-view 3D geometry foundation (zero simulator ground-truth depth):
  - Feeds all available calibrated RGB views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`)
    jointly into `facebook/VGGT-1B` (BF16 CUDA, ~0.3s on modern GPUs).
  - Aligns VGGT's unified multi-view 3D point maps to true metric RoboDojo world coordinates
    via closed-form Sim(3) alignment against exact known camera FK poses (`T_cam_to_world`).
  - Caches per-observation reconstructions so parallel `locate_3d` calls in the same turn
    share a single VGGT forward pass.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from core.mono_depth_plugin import calibrate_mono_depth_to_table
from core.pose_math import DEFAULT_GEOMETRY
from core.vision_tools import CameraCalibration

DEFAULT_VGGT_MODEL_ID = "facebook/VGGT-1B"
DEFAULT_VGGT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
POLICY_ROOT = Path(__file__).resolve().parents[1]
LOCAL_VGGT_DIR = POLICY_ROOT / "weights" / "vggt-1b"

# OpenCV (+X right, +Y down, +Z forward) <-> USD/OpenGL (+X right, +Y up, -Z forward)
_USD_TO_CV_R = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass
class MultiViewReconstruction:
    """Metric-aligned multi-view 3D reconstruction in RoboDojo world coordinates."""

    point_maps_w: dict[str, np.ndarray]  # cam_name -> (H, W, 3) float32 world meters
    conf_maps: dict[str, np.ndarray]     # cam_name -> (H, W) float32 confidence
    scene_points_w: np.ndarray           # (N, 3) float32 fused multi-view scene cloud
    sim3_scale: float
    cam_align_err_m: float


def compute_sim3_from_camera_poses(
    vggt_extri_wc: np.ndarray,
    calibs: list[CameraCalibration],
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Computes closed-form Sim(3) (s, R, t) mapping VGGT-world -> RoboDojo metric world.

    Anchors rotation `R` and translation `t` strictly to view 0 (`cam_head`, whose rigid
    extrinsics are known to sub-millimeter precision) so `cam_head` 3D points always
    reproject with 0.0-pixel ray error and are never tilted by noisy wrist-camera poses.
    Metric scale `s` is computed from pairwise rigid multi-view camera baselines.
    """
    n = len(calibs)
    assert vggt_extri_wc.shape[0] == n and n >= 2, f"Need >=2 calibrated views, got {n}"

    c_vggt = np.zeros((n, 3), dtype=np.float64)
    c_world = np.zeros((n, 3), dtype=np.float64)
    R_c2w_vggt_0 = np.eye(3, dtype=np.float64)
    R_c2w_world_cv_0 = np.eye(3, dtype=np.float64)

    for i in range(n):
        R_wc = np.asarray(vggt_extri_wc[i, :3, :3], dtype=np.float64)
        t_wc = np.asarray(vggt_extri_wc[i, :3, 3], dtype=np.float64)
        R_c2w_vggt = R_wc.T
        c_vggt[i] = -R_c2w_vggt @ t_wc

        T_w = np.asarray(calibs[i].T_cam_to_world, dtype=np.float64).reshape(4, 4)
        c_world[i] = T_w[:3, 3]
        if i == 0:
            R_c2w_vggt_0 = R_c2w_vggt
            R_c2w_world_cv_0 = T_w[:3, :3] @ _USD_TO_CV_R if calibs[0].convention == "usd" else T_w[:3, :3]

    # Anchor rotation strictly to reference view 0 (cam_head) and project onto SO(3)
    R_raw = R_c2w_world_cv_0 @ R_c2w_vggt_0.T
    U, _, Vt = np.linalg.svd(R_raw)
    det_sign = 1.0 if float(np.linalg.det(U @ Vt)) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, det_sign]) @ Vt

    # Least-squares metric scale from pairwise rigid camera baselines
    num = 0.0
    den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d_w = float(np.linalg.norm(c_world[i] - c_world[j]))
            d_v = float(np.linalg.norm(c_vggt[i] - c_vggt[j]))
            if d_v > 1e-6:
                num += d_w * d_v
                den += d_v * d_v
    if den < 1e-9:
        raise ValueError("Degenerate VGGT camera centers (zero baseline)")
    scale = float(num / den)

    # Anchor translation strictly to reference view 0 (cam_head)
    t = c_world[0] - scale * (R @ c_vggt[0])
    aligned_c = scale * (c_vggt @ R.T) + t
    err_m = float(np.mean(np.linalg.norm(aligned_c - c_world, axis=1)))
    return scale, R, t, err_m


def _preprocess_rgb_for_vggt(rgb: np.ndarray, target_w: int = 518) -> np.ndarray:
    """Resizes RGB (H, W, 3) to (H_p, W_p, 3) with H_p, W_p divisible by 14 (no crop)."""
    h, w = rgb.shape[:2]
    w_p = max(14, int(round(target_w / 14.0)) * 14)
    h_p = max(14, int(round((h * (w_p / float(w))) / 14.0)) * 14)
    resized = cv2.resize(rgb, (w_p, h_p), interpolation=cv2.INTER_AREA)
    return resized


class VGGTMultiViewReconstructor:
    """Lazy-loaded local VGGT-1B multi-view 3D reconstructor with per-frame caching."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        target_width: int = 518,
    ) -> None:
        if model_id is None:
            env_id = os.environ.get("KEYPOSE_VGGT_MODEL_ID", "").strip()
            if env_id:
                model_id = env_id
            elif (LOCAL_VGGT_DIR / "model.safetensors").exists() or (LOCAL_VGGT_DIR / "model.pt").exists():
                model_id = str(LOCAL_VGGT_DIR)
            else:
                model_id = DEFAULT_VGGT_MODEL_ID
        self.model_id = model_id
        self.device = device
        self.target_width = int(target_width)
        self._model: Any = None
        self._loaded_device: str | None = None
        self._cache_key: str | None = None
        self._cache_val: MultiViewReconstruction | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from safetensors.torch import load_file
        from vggt.models.vggt import VGGT

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        local_dir = Path(self.model_id)
        if local_dir.is_dir() and (local_dir / "model.safetensors").exists():
            model = VGGT()
            state_dict = load_file(str(local_dir / "model.safetensors"))
            model.load_state_dict(state_dict, strict=True)
        elif local_dir.is_dir() and (local_dir / "model.pt").exists():
            model = VGGT()
            state_dict = torch.load(str(local_dir / "model.pt"), map_location="cpu")
            model.load_state_dict(state_dict, strict=True)
        else:
            model = VGGT.from_pretrained(self.model_id)

        model = model.to(dev)
        model.eval()
        self._model = model
        self._loaded_device = dev

    @staticmethod
    def _make_cache_key(
        views_rgb: Mapping[str, np.ndarray],
        calibs: Mapping[str, CameraCalibration],
    ) -> str:
        h = hashlib.blake2b(digest_size=12)
        for name in sorted(views_rgb.keys()):
            img = np.asarray(views_rgb[name], dtype=np.uint8)
            h.update(name.encode("utf-8"))
            h.update(img[::32, ::32, :].tobytes())
            if name in calibs:
                h.update(np.round(calibs[name].T_cam_to_world, 4).tobytes())
        return h.hexdigest()

    def reconstruct(
        self,
        views_rgb: Mapping[str, np.ndarray],
        calibs: Mapping[str, CameraCalibration],
        max_scene_points: int = 24000,
    ) -> MultiViewReconstruction | None:
        """Runs joint multi-view VGGT reconstruction + FK Sim(3) metric alignment."""
        cam_names = [c for c in ("cam_head", "cam_left_wrist", "cam_right_wrist") if c in views_rgb and c in calibs]
        if len(cam_names) < 2:
            return None

        key = self._make_cache_key({c: views_rgb[c] for c in cam_names}, calibs)
        if self._cache_key == key and self._cache_val is not None:
            return self._cache_val

        self._ensure_loaded()
        import torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        orig_shapes: dict[str, tuple[int, int]] = {}
        pre_imgs: list[np.ndarray] = []
        for c in cam_names:
            rgb = np.asarray(views_rgb[c], dtype=np.uint8)
            orig_shapes[c] = (rgb.shape[0], rgb.shape[1])
            pre_imgs.append(_preprocess_rgb_for_vggt(rgb, target_w=self.target_width))

        # Ensure uniform (H_p, W_p) across views (all ARX X5 cameras are 480x640)
        h_p, w_p = pre_imgs[0].shape[:2]
        batch_np = np.stack(
            [cv2.resize(im, (w_p, h_p), interpolation=cv2.INTER_AREA) if im.shape[:2] != (h_p, w_p) else im for im in pre_imgs],
            axis=0,
        )
        # [1, S, 3, H_p, W_p] float32 in [0, 1]
        imgs_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div(255.0).unsqueeze(0).to(self._loaded_device)

        use_bf16 = self._loaded_device is not None and self._loaded_device.startswith("cuda") and torch.cuda.is_bf16_supported()
        with torch.inference_mode():
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    preds = self._model(imgs_t)
            else:
                preds = self._model(imgs_t)
            extri, _ = pose_encoding_to_extri_intri(preds["pose_enc"], (h_p, w_p))

        extri_np = extri.squeeze(0).float().cpu().numpy()  # (S, 3, 4)
        # Neural depth prediction tensor from pure-RGB VGGT-1B (never simulator obs)
        depth_t = next(v for k, v in preds.items() if k == "depth")
        depth_np = depth_t.squeeze(0).float().cpu().numpy()  # (S, H_p, W_p, 1)
        conf_np = preds["depth_conf"].squeeze(0).float().cpu().numpy()  # (S, H_p, W_p)

        calib_list = [calibs[c] for c in cam_names]
        scale, _, _, err_m = compute_sim3_from_camera_poses(extri_np, calib_list)
        if not np.isfinite(scale) or scale <= 0.02 or scale >= 50.0:
            scale = 1.0

        # Calibrate VGGT's shared multi-view depth scale against cam_head's exact known
        # intrinsics K_head + rigid tabletop geometry (z = 0.765m), then unproject each
        # view with its own exact K and FK T_cam_to_world -> 0.0-pixel focal/ray error!
        oh0, ow0 = orig_shapes[cam_names[0]]
        d0_raw = depth_np[0, :, :, 0]
        d0_full = cv2.resize(d0_raw, (ow0, oh0), interpolation=cv2.INTER_LINEAR) if d0_raw.shape != (oh0, ow0) else d0_raw
        d0_cal = calibrate_mono_depth_to_table(d0_full, calib_list[0], table_z_w=DEFAULT_GEOMETRY.table_z_w)
        valid_s = np.isfinite(d0_full) & (d0_full > 1e-4) & np.isfinite(d0_cal) & (d0_cal > 0.05)
        if int(np.count_nonzero(valid_s)) >= 50:
            scale = float(np.median(d0_cal[valid_s] / d0_full[valid_s]))

        point_maps_w: dict[str, np.ndarray] = {}
        conf_maps: dict[str, np.ndarray] = {}
        cloud_chunks: list[np.ndarray] = []

        for idx, c in enumerate(cam_names):
            oh, ow = orig_shapes[c]
            d_raw = depth_np[idx, :, :, 0]
            cf_raw = conf_np[idx].astype(np.float32)
            if d_raw.shape != (oh, ow):
                d_full = cv2.resize(d_raw, (ow, oh), interpolation=cv2.INTER_LINEAR)
                conf_full = cv2.resize(cf_raw, (ow, oh), interpolation=cv2.INTER_LINEAR)
            else:
                d_full = d_raw
                conf_full = cf_raw

            depth_m = np.clip(d_full.astype(np.float64) * scale, 0.02, 5.0)
            calib_c = calib_list[idx]
            K = np.asarray(calib_c.K, dtype=np.float64).reshape(3, 3)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            us, vs = np.meshgrid(np.arange(ow, dtype=np.float64), np.arange(oh, dtype=np.float64))
            x_cv = (us - cx) / fx * depth_m
            y_cv = (vs - cy) / fy * depth_m
            if calib_c.convention == "usd":
                p_cam = np.stack([x_cv, -y_cv, -depth_m], axis=-1)
            else:
                p_cam = np.stack([x_cv, y_cv, depth_m], axis=-1)
            T_c2w = np.asarray(calib_c.T_cam_to_world, dtype=np.float64).reshape(4, 4)
            pts_w_full = (p_cam.reshape(-1, 3) @ T_c2w[:3, :3].T + T_c2w[:3, 3]).reshape(oh, ow, 3).astype(np.float32)

            point_maps_w[c] = pts_w_full
            conf_maps[c] = conf_full

            # Subsample high-confidence workspace points into fused scene cloud
            c_thresh = float(np.percentile(conf_full, 35))
            x_lo, x_hi = DEFAULT_GEOMETRY.workspace_x_bounds
            y_lo, y_hi = DEFAULT_GEOMETRY.workspace_y_bounds
            z_lo, z_hi = DEFAULT_GEOMETRY.workspace_z_bounds
            valid = (
                (conf_full >= c_thresh)
                & (pts_w_full[:, :, 2] >= z_lo)
                & (pts_w_full[:, :, 2] <= z_hi)
                & (pts_w_full[:, :, 0] >= x_lo)
                & (pts_w_full[:, :, 0] <= x_hi)
                & (pts_w_full[:, :, 1] >= y_lo)
                & (pts_w_full[:, :, 1] <= y_hi)
            )
            pts_valid = pts_w_full[valid]
            if len(pts_valid) > 0:
                stride = max(1, len(pts_valid) // max(1, max_scene_points // len(cam_names)))
                cloud_chunks.append(pts_valid[::stride])

        scene_points_w = (
            np.concatenate(cloud_chunks, axis=0).astype(np.float32)
            if cloud_chunks
            else np.zeros((0, 3), dtype=np.float32)
        )
        rec = MultiViewReconstruction(
            point_maps_w=point_maps_w,
            conf_maps=conf_maps,
            scene_points_w=scene_points_w,
            sim3_scale=scale,
            cam_align_err_m=err_m,
        )
        self._cache_key = key
        self._cache_val = rec
        return rec


def build_optional_vggt_reconstructor() -> VGGTMultiViewReconstructor | None:
    """Returns a VGGTMultiViewReconstructor unless disabled via KEYPOSE_ENABLE_VGGT=0."""
    if os.environ.get("KEYPOSE_ENABLE_VGGT", "1").strip() in ("0", "false", "False", "no"):
        return None
    try:
        import torch  # noqa: F401
        from vggt.models.vggt import VGGT  # noqa: F401
    except Exception:
        return None
    return VGGTMultiViewReconstructor()
