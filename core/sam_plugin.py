"""Optional local SAM2.1-Tiny point-prompted segmentation plugin for Module 3.

Pure-RGB, zero-network (`local_files_only=True`), lazy-loaded wrapper that
implements the `segment_fn(img_rgb, u, v) -> mask_bool` interface expected by
`VisionToolkit`. When disabled or unavailable in a minimal environment, the
factory returns `None` and `VisionToolkit` degrades gracefully to point-only
3D lifting.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

SAM2_HF_REPO = "facebook/sam2.1-hiera-tiny"
SAM2_HF_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
_POLICY_WEIGHTS_SAM2 = Path(__file__).resolve().parents[1] / "weights" / "sam2.1-hiera-tiny"
DEFAULT_SAM2_MODEL_PATH = "/mnt/FermiBotNas/huggingface/models/facebook/sam2.1-hiera-tiny"


def _resolve_sam2_source(model_path: str | None) -> tuple[str, bool, str | None]:
    """Returns (source_path_or_repo, local_files_only, revision)."""
    if model_path:
        return (str(model_path), True, None)
    env_p = os.environ.get("KEYPOSE_SAM2_MODEL_PATH", "").strip()
    if env_p:
        return (env_p, Path(env_p).exists(), None if Path(env_p).exists() else SAM2_HF_REVISION)
    if _POLICY_WEIGHTS_SAM2.exists():
        return (str(_POLICY_WEIGHTS_SAM2), True, None)
    if Path(DEFAULT_SAM2_MODEL_PATH).exists():
        return (DEFAULT_SAM2_MODEL_PATH, True, None)
    return (SAM2_HF_REPO, False, SAM2_HF_REVISION)


class SAM21Segmenter:
    """Point-prompted RGB instance segmenter backed by HuggingFace Transformers Sam2Model."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        use_bf16: bool = True,
        min_iou_score: float = 0.35,
        max_mask_area_frac: float = 0.25,
    ) -> None:
        src, local_only, rev = _resolve_sam2_source(model_path)
        self.model_path = src
        self.local_files_only = local_only
        self.revision = rev
        self.device_override = device
        self.use_bf16 = bool(use_bf16)
        self.min_iou_score = float(min_iou_score)
        self.max_mask_area_frac = float(max_mask_area_frac)
        self._device: str | None = None
        self._processor: Any = None
        self._model: Any = None
        self.last_iou_score: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import Sam2Model, Sam2Processor

        if self.local_files_only and not Path(self.model_path).exists():
            raise FileNotFoundError(f"SAM2.1 model path not found: {self.model_path}")

        dev = self.device_override or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = dev
        kw: dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.revision:
            kw["revision"] = self.revision
        self._processor = Sam2Processor.from_pretrained(self.model_path, **kw)
        model = Sam2Model.from_pretrained(self.model_path, **kw)
        if dev.startswith("cuda") and self.use_bf16 and torch.cuda.is_bf16_supported():
            model = model.to(device=dev, dtype=torch.bfloat16)
        else:
            model = model.to(device=dev)
        self._model = model.eval()

    def unload(self) -> None:
        """Releases model references (useful for cleanup or memory management)."""
        self._model = None
        self._processor = None
        self._device = None
        self.last_iou_score = 0.0

    def __call__(self, img_rgb: np.ndarray, u: float, v: float) -> np.ndarray:
        """Segments the object at pixel (u, v) in an RGB uint8 image.

        Returns a boolean mask of shape (H, W). If the predicted mask quality
        is below `min_iou_score`, returns an all-False mask so callers fall back
        cleanly to the raw 2D point.
        """
        import torch
        from PIL import Image

        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {img_rgb.shape}")

        self._ensure_loaded()
        h, w = img_rgb.shape[:2]
        u_clamped = float(np.clip(u, 0.0, max(w - 1, 0)))
        v_clamped = float(np.clip(v, 0.0, max(h - 1, 0)))

        pil_img = Image.fromarray(np.asarray(img_rgb, dtype=np.uint8))
        inputs = self._processor(
            images=pil_img,
            input_points=[[[[u_clamped, v_clamped]]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        assert self._device is not None
        inputs = inputs.to(self._device)
        if self._device.startswith("cuda") and self.use_bf16 and torch.cuda.is_bf16_supported():
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        masks = self._processor.post_process_masks(
            outputs.pred_masks.float().cpu(),
            inputs["original_sizes"],
        )[0]
        scores = outputs.iou_scores.float().cpu()[0, 0]
        ui = int(np.clip(round(u_clamped), 0, max(w - 1, 0)))
        vi = int(np.clip(round(v_clamped), 0, max(h - 1, 0)))
        total_px = float(max(h * w, 1))

        best_mask: np.ndarray | None = None
        best_score = -1.0
        for idx in range(int(scores.shape[0])):
            sc = float(scores[idx])
            if sc < self.min_iou_score:
                continue
            cand = (masks[0, idx] > 0).numpy().astype(bool)
            area_frac = float(cand.sum()) / total_px
            if area_frac <= 0.0 or area_frac > self.max_mask_area_frac:
                continue
            if not cand[vi, ui]:
                continue
            if sc > best_score:
                best_score = sc
                best_mask = cand

        if best_mask is None:
            self.last_iou_score = float(torch.max(scores)) if scores.numel() > 0 else 0.0
            return np.zeros((h, w), dtype=bool)
        self.last_iou_score = best_score
        return best_mask


def build_optional_sam_segmenter(
    model_path: str | None = None,
    enabled: bool = True,
    device: str | None = None,
) -> SAM21Segmenter | None:
    """Returns a lazy SAM21Segmenter if enabled and dependencies are available, else None."""
    if not enabled:
        return None
    env_flag = os.environ.get("KEYPOSE_ENABLE_SAM2", "1").strip().lower()
    if env_flag in ("0", "false", "no", "off"):
        return None
    src, local_only, _ = _resolve_sam2_source(model_path)
    if local_only and not Path(src).exists():
        return None
    try:
        import torch  # noqa: F401
        from transformers import Sam2Model, Sam2Processor  # noqa: F401
    except Exception:
        return None
    return SAM21Segmenter(model_path=model_path, device=device)
