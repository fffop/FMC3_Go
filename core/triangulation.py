"""Multi-View Calibrated RGB Ray Triangulation (Zero Simulator Depth, 100% Task-Agnostic).

Provides closed-form N-view least-squares 3D ray intersection for calibrated RGB cameras
(e.g., head camera + FK-calibrated wrist camera, or two displaced wrist camera poses):
  - `triangulate_rays_world(rays)`: solves min_p sum_i ||(I - d_i d_i^T)(p - o_i)||^2
    with exact positive-depth cheirality checks, pairwise parallax angle, and RMS ray-skew
    residual in meters.
  - `triangulate_pixels_world(observations)`: convenience wrapper taking `(calib, u, v)` tuples.

Completely immune to monocular depth scale drift or tabletop relief flattening whenever
two or more calibrated views observe the same physical point with sufficient parallax.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from core.vision_tools import CameraCalibration, pixel_to_world_ray


@dataclass(frozen=True)
class TriangulationResult:
    """Outcome of multi-view 3D ray triangulation in world coordinates."""

    ok: bool
    xyz_world: tuple[float, float, float] | None
    rms_residual_m: float
    max_parallax_deg: float
    num_views: int
    depths_m: tuple[float, ...] = ()
    note: str = "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "xyz_world": [round(float(v), 4) for v in self.xyz_world] if self.xyz_world is not None else None,
            "rms_residual_m": round(float(self.rms_residual_m), 5) if math.isfinite(self.rms_residual_m) else None,
            "max_parallax_deg": round(float(self.max_parallax_deg), 2),
            "num_views": int(self.num_views),
            "depths_m": [round(float(d), 4) for d in self.depths_m],
            "note": self.note,
        }


def triangulate_rays_world(
    rays: Sequence[tuple[np.ndarray, np.ndarray]],
    min_parallax_deg: float = 3.0,
    max_residual_m: float = 0.035,
    min_depth_m: float = 0.02,
    max_depth_m: float = 4.0,
) -> TriangulationResult:
    """Solves closed-form N-view least-squares ray intersection in world coordinates.

    Each ray is `(origin_w, dir_w)` where `dir_w` is normalized internally.
    Minimizes `sum_i ||(I - d_i d_i^T) (p - o_i)||^2` via the 3x3 normal equation
    `A p = b`, where `A = sum_i (I - d_i d_i^T)` and `b = sum_i (I - d_i d_i^T) o_i`.
    """
    n = len(rays)
    if n < 2:
        return TriangulationResult(False, None, float("inf"), 0.0, n, (), "need at least 2 rays")

    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    for o_raw, d_raw in rays:
        o = np.asarray(o_raw, dtype=np.float64).reshape(3)
        d = np.asarray(d_raw, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(d))
        if not (np.all(np.isfinite(o)) and np.all(np.isfinite(d)) and norm > 1e-9):
            return TriangulationResult(False, None, float("inf"), 0.0, n, (), "invalid ray vector")
        origins.append(o)
        dirs.append(d / norm)

    # Compute maximum pairwise ray parallax angle
    max_parallax_deg = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            cos_ang = float(np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_ang))
            # Handle opposite directions gracefully (angle between lines in [0, 90] or rays in [0, 180])
            eff_deg = min(ang_deg, 180.0 - ang_deg)
            if eff_deg > max_parallax_deg:
                max_parallax_deg = eff_deg

    if max_parallax_deg < float(min_parallax_deg):
        return TriangulationResult(
            False,
            None,
            float("inf"),
            max_parallax_deg,
            n,
            (),
            f"insufficient parallax ({max_parallax_deg:.2f} deg < {min_parallax_deg:.1f} deg)",
        )

    eye3 = np.eye(3, dtype=np.float64)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        proj = eye3 - np.outer(d, d)
        A += proj
        b += proj @ o

    # Check conditioning before solving
    svals = np.linalg.svd(A, compute_uv=False)
    if svals[-1] < 1e-7:
        return TriangulationResult(False, None, float("inf"), max_parallax_deg, n, (), "degenerate near-parallel rays")

    p = np.linalg.solve(A, b)
    if not np.all(np.isfinite(p)):
        return TriangulationResult(False, None, float("inf"), max_parallax_deg, n, (), "non-finite solution")

    # Cheirality (positive depth along every ray) & perpendicular ray-to-point residuals
    depths: list[float] = []
    sq_dists: list[float] = []
    for o, d in zip(origins, dirs):
        v = p - o
        t = float(np.dot(v, d))
        if t < float(min_depth_m) or t > float(max_depth_m):
            return TriangulationResult(
                False,
                None,
                float("inf"),
                max_parallax_deg,
                n,
                tuple(depths),
                f"cheirality/depth check failed (t={t:.3f}m)",
            )
        depths.append(t)
        perp = v - t * d
        sq_dists.append(float(np.dot(perp, perp)))

    rms_residual = math.sqrt(sum(sq_dists) / float(n))
    if rms_residual > float(max_residual_m):
        return TriangulationResult(
            False,
            (float(p[0]), float(p[1]), float(p[2])),
            rms_residual,
            max_parallax_deg,
            n,
            tuple(depths),
            f"ray skew residual {rms_residual * 1000:.1f}mm exceeds {max_residual_m * 1000:.1f}mm",
        )

    return TriangulationResult(
        True,
        (float(p[0]), float(p[1]), float(p[2])),
        rms_residual,
        max_parallax_deg,
        n,
        tuple(depths),
        "ok",
    )


def triangulate_pixels_world(
    observations: Sequence[tuple[CameraCalibration, float, float]],
    min_parallax_deg: float = 3.0,
    max_residual_m: float = 0.035,
    min_depth_m: float = 0.02,
    max_depth_m: float = 4.0,
) -> TriangulationResult:
    """Triangulates a 3D world point from N calibrated `(calib, u, v)` pixel observations."""
    rays = [pixel_to_world_ray(u, v, calib) for calib, u, v in observations]
    return triangulate_rays_world(
        rays,
        min_parallax_deg=min_parallax_deg,
        max_residual_m=max_residual_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )
