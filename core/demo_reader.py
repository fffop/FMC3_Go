"""Module 4: Ephemeral Test-Time Official Demo Video Keyframe Reader.

Strictly complies with RoboDojo Agent Track Rules (Allowlist #3 & Denylist D/E):
  - Invoked ONLY at Test-Time after an episode starts.
  - Reads ONLY visual keyframes from official RoboDojo demonstration videos
    (explicitly NEVER reads, parses, or replays demonstration action trajectories).
  - Strictly ephemeral in-memory buffer: NEVER writes distilled guides/summaries to
    disk, and `reset()` completely destroys all loaded frames so zero cross-episode
    leakage can occur.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DemoKeyframe:
    """One uniformly sampled RGB keyframe from an official demonstration video."""

    frame_index: int
    total_frames: int
    progress_frac: float
    rgb: np.ndarray  # (H, W, 3) uint8 RGB


class EphemeralDemoReader:
    """In-memory-only test-time official demo keyframe inspector (wiped on every reset)."""

    def __init__(self, official_data_root: str | Path | None = None) -> None:
        self._data_root = Path(official_data_root) if official_data_root else None
        self._keyframes: list[DemoKeyframe] = []
        self._active_source: str | None = None

    def reset(self) -> None:
        """Mandatory per-episode cleanup: destroys all test-time demo frames in memory."""
        self._keyframes.clear()
        self._active_source = None

    @property
    def is_available(self) -> bool:
        return self._data_root is not None and self._data_root.exists()

    @property
    def loaded_count(self) -> int:
        return len(self._keyframes)

    def find_official_demo_video(self, task_name: str) -> Path | None:
        """Locates an official demo MP4 strictly inside `official_data_root` for `task_name`.

        Note: `task_name` is used ONLY to locate the official demo data directory per Rule 3C.
        """
        if self._data_root is None or not self._data_root.exists() or not task_name:
            return None
        # Search standard official RoboDojo data layouts under official_data_root/<task_name>/
        candidates = [
            self._data_root / task_name,
            self._data_root / "data" / task_name,
            self._data_root / "videos" / task_name,
        ]
        for base in candidates:
            if base.is_dir():
                mp4s = sorted(base.rglob("*.mp4"))
                if mp4s:
                    return mp4s[0]
        return None

    def load_keyframes_from_frames(
        self,
        frames_rgb: list[np.ndarray],
        max_keyframes: int = 6,
        source_label: str = "memory",
        strategy: str = "change_point",
    ) -> list[DemoKeyframe]:
        """Samples up to `max_keyframes` RGB frames into the ephemeral episode buffer.

        Strategies:
          - `"change_point"` (default, industry standard): always keeps first & last frames,
            and selects intermediate frames at peaks of visual frame-to-frame L1 change energy
            with minimum temporal spacing so key manipulation transitions are never missed.
          - `"uniform"`: uniform temporal spacing.
        """
        self.reset()
        n = len(frames_rgb)
        if n == 0 or max_keyframes <= 0:
            return []
        k = min(n, int(max_keyframes))
        if k <= 2 or strategy == "uniform" or n <= k:
            indices = np.linspace(0, n - 1, k).round().astype(int).tolist()
        else:
            # Downsample frames to 32x32 for fast visual change-point energy scoring
            small = [
                np.asarray(f, dtype=np.float32)[:: max(1, f.shape[0] // 32), :: max(1, f.shape[1] // 32)]
                for f in frames_rgb
            ]
            energies = np.zeros(n, dtype=np.float64)
            for i in range(1, n):
                energies[i] = float(np.mean(np.abs(small[i] - small[i - 1])))
            selected = [0, n - 1]
            min_gap = max(1, n // (k + 1))
            ranked = np.argsort(-energies)
            for idx in ranked:
                idx_i = int(idx)
                if len(selected) >= k:
                    break
                if all(abs(idx_i - s) >= min_gap for s in selected):
                    selected.append(idx_i)
            # Fill any remaining slots uniformly if video had long static segments
            if len(selected) < k:
                for cand in np.linspace(0, n - 1, k).round().astype(int).tolist():
                    if len(selected) >= k:
                        break
                    if cand not in selected:
                        selected.append(int(cand))
            indices = sorted(selected)

        self._keyframes = [
            DemoKeyframe(
                frame_index=int(idx),
                total_frames=n,
                progress_frac=round(float(idx) / max(1, n - 1), 3),
                rgb=np.asarray(frames_rgb[idx], dtype=np.uint8).copy(),
            )
            for idx in indices
        ]
        self._active_source = source_label
        return list(self._keyframes)

    def inspect_official_demo(
        self, task_name: str, max_keyframes: int = 6
    ) -> dict[str, Any]:
        """Test-time tool entrypoint: loads visual keyframes only (never actions) for current episode."""
        vid_path = self.find_official_demo_video(task_name)
        if vid_path is None:
            return {
                "ok": False,
                "keyframes_loaded": 0,
                "note": "No official demonstration video found under configured official_data_root.",
            }
        try:
            import imageio.v3 as iio
            all_frames = list(iio.imiter(str(vid_path)))
            kfs = self.load_keyframes_from_frames(
                [np.asarray(f, dtype=np.uint8) for f in all_frames],
                max_keyframes=max_keyframes,
                source_label=vid_path.name,
            )
            return {
                "ok": len(kfs) > 0,
                "keyframes_loaded": len(kfs),
                "progress_points": [kf.progress_frac for kf in kfs],
                "note": "Visual keyframes loaded into ephemeral episode buffer (no actions read; cleared on reset).",
            }
        except Exception as e:
            return {"ok": False, "keyframes_loaded": 0, "note": f"Failed to read demo video: {e}"}

    def get_keyframes(self) -> list[DemoKeyframe]:
        return list(self._keyframes)
