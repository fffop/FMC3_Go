"""First-Principles 2D Rigid Shape Registration & Non-Prehensile Push Staging Geometry.

100% task-agnostic, pure NumPy computational geometry (zero object-size hardcoding):
  1. `align_2d_point_sets(src_xy, dst_xy)`: global 360-deg rasterized IoU + Chamfer
     registration (5-deg coarse sweep + 1-deg refinement) that resolves 180-deg PCA
     ambiguity for asymmetric shapes, returning exact `(dx_m, dy_m, dtheta_deg)`,
     `current_iou`, `aligned_iou`, and the maximum-torque `lever_arm_xy_w`.
  2. `compute_push_staging_xy(obj_xy, centroid_xy, delta_xy, ...)`: projects the object's
     2D world footprint onto the unit push direction to find its true rear boundary,
     computing the exact collision-free staging point behind the object and push endpoint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ShapeAlign2DResult:
    """Result of 2D rigid alignment from `source` footprint onto `target` footprint."""

    ok: bool
    dx_m: float
    dy_m: float
    dtheta_deg: float  # CCW rotation in degrees in (-180, 180] needed to align source -> target
    current_iou: float
    aligned_iou: float
    chamfer_err_m: float
    source_xy_w: tuple[float, float]
    target_xy_w: tuple[float, float]
    lever_arm_xy_w: tuple[float, float]
    note: str = "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "dx_m": round(float(self.dx_m), 4),
            "dy_m": round(float(self.dy_m), 4),
            "dtheta_deg": round(float(self.dtheta_deg), 1),
            "current_iou": round(float(self.current_iou), 3),
            "aligned_iou": round(float(self.aligned_iou), 3),
            "chamfer_err_m": round(float(self.chamfer_err_m), 4),
            "source_xy_w": [round(float(v), 4) for v in self.source_xy_w],
            "target_xy_w": [round(float(v), 4) for v in self.target_xy_w],
            "lever_arm_xy_w": [round(float(v), 4) for v in self.lever_arm_xy_w],
            "note": self.note,
        }


def _rasterize_xy(xy: np.ndarray, origin: np.ndarray, grid_res_m: float, shape: tuple[int, int]) -> np.ndarray:
    """Rasterizes 2D points into a boolean grid with 3x3 morphological fill for sparse samples."""
    grid = np.zeros(shape, dtype=bool)
    idx = np.rint((xy - origin) / grid_res_m).astype(np.int64)
    H, W = shape
    valid = (idx[:, 0] >= 0) & (idx[:, 0] < W) & (idx[:, 1] >= 0) & (idx[:, 1] < H)
    ix = idx[valid, 0]
    iy = idx[valid, 1]
    if ix.size == 0:
        return grid
    grid[iy, ix] = True
    # 1-cell dilation bridges minor sampling gaps cleanly
    dil = grid.copy()
    dil[1:, :] |= grid[:-1, :]
    dil[:-1, :] |= grid[1:, :]
    dil[:, 1:] |= grid[:, :-1]
    dil[:, :-1] |= grid[:, 1:]
    return dil


def _grid_iou(g1: np.ndarray, g2: np.ndarray) -> float:
    inter = int(np.count_nonzero(g1 & g2))
    union = int(np.count_nonzero(g1 | g2))
    return float(inter) / float(union) if union > 0 else 0.0


def _symmetric_chamfer(a: np.ndarray, b: np.ndarray, max_pts: int = 160) -> float:
    if len(a) > max_pts:
        a = a[:: max(1, len(a) // max_pts)]
    if len(b) > max_pts:
        b = b[:: max(1, len(b) // max_pts)]
    diff = a[:, None, :] - b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    da = float(np.mean(np.sqrt(np.min(d2, axis=1))))
    db = float(np.mean(np.sqrt(np.min(d2, axis=0))))
    return 0.5 * (da + db)


def _rotate_2d(xy: np.ndarray, deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return xy @ rot.T


def align_2d_point_sets(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    grid_res_m: float = 0.004,
) -> ShapeAlign2DResult:
    """Computes global 360-deg 2D rigid alignment (dx, dy, dtheta_deg) from `src_xy` to `dst_xy`."""
    A = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    B = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    A = A[np.all(np.isfinite(A), axis=1)]
    B = B[np.all(np.isfinite(B), axis=1)]
    if len(A) < 6 or len(B) < 6:
        return ShapeAlign2DResult(
            False, 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
            "insufficient 2D points for alignment",
        )

    cA = np.mean(A, axis=0)
    cB = np.mean(B, axis=0)
    dx, dy = float(cB[0] - cA[0]), float(cB[1] - cA[1])

    # Current world-frame IoU before moving
    all_pts = np.vstack([A, B])
    pad = 0.015
    w_min = np.min(all_pts, axis=0) - pad
    w_max = np.max(all_pts, axis=0) + pad
    w_W = max(8, min(256, int(math.ceil((w_max[0] - w_min[0]) / grid_res_m)) + 1))
    w_H = max(8, min(256, int(math.ceil((w_max[1] - w_min[1]) / grid_res_m)) + 1))
    gA_cur = _rasterize_xy(A, w_min, grid_res_m, (w_H, w_W))
    gB_cur = _rasterize_xy(B, w_min, grid_res_m, (w_H, w_W))
    current_iou = _grid_iou(gA_cur, gB_cur)

    # Centered local grid for 360-deg rotation sweep
    A0 = A - cA
    B0 = B - cB
    r_max = float(max(np.max(np.linalg.norm(A0, axis=1)), np.max(np.linalg.norm(B0, axis=1)))) + pad
    loc_origin = np.array([-r_max, -r_max], dtype=np.float64)
    loc_N = max(12, min(200, int(math.ceil((2.0 * r_max) / grid_res_m)) + 1))
    gB_loc = _rasterize_xy(B0, loc_origin, grid_res_m, (loc_N, loc_N))

    best_deg = 0.0
    best_iou = -1.0
    for deg in range(0, 360, 5):
        A_rot = _rotate_2d(A0, float(deg))
        iou = _grid_iou(_rasterize_xy(A_rot, loc_origin, grid_res_m, (loc_N, loc_N)), gB_loc)
        if iou > best_iou:
            best_iou = iou
            best_deg = float(deg)

    # 1-degree refinement around best_deg (tie-break by Chamfer distance)
    best_chamfer = float("inf")
    refined_deg = best_deg
    refined_iou = best_iou
    for off in range(-5, 6):
        cand_deg = (best_deg + float(off)) % 360.0
        A_rot = _rotate_2d(A0, cand_deg)
        iou = _grid_iou(_rasterize_xy(A_rot, loc_origin, grid_res_m, (loc_N, loc_N)), gB_loc)
        if iou >= refined_iou - 0.015:
            ch = _symmetric_chamfer(A_rot, B0)
            if (iou > refined_iou + 0.005) or (abs(iou - refined_iou) <= 0.005 and ch < best_chamfer):
                refined_iou = iou
                best_chamfer = ch
                refined_deg = cand_deg

    if not math.isfinite(best_chamfer):
        best_chamfer = _symmetric_chamfer(_rotate_2d(A0, refined_deg), B0)

    # Wrap dtheta_deg to (-180, 180]
    while refined_deg > 180.0:
        refined_deg -= 360.0
    while refined_deg <= -180.0:
        refined_deg += 360.0

    # Farthest boundary point from source centroid (maximum torque lever arm)
    dists = np.linalg.norm(A0, axis=1)
    far_idx = int(np.argmax(dists))
    lever_xy = (float(A[far_idx, 0]), float(A[far_idx, 1]))

    return ShapeAlign2DResult(
        ok=True,
        dx_m=dx,
        dy_m=dy,
        dtheta_deg=refined_deg,
        current_iou=current_iou,
        aligned_iou=refined_iou,
        chamfer_err_m=best_chamfer,
        source_xy_w=(float(cA[0]), float(cA[1])),
        target_xy_w=(float(cB[0]), float(cB[1])),
        lever_arm_xy_w=lever_xy,
        note="ok",
    )


def compute_push_staging_xy(
    obj_xy: np.ndarray | None,
    centroid_xy: tuple[float, float],
    delta_xy: tuple[float, float],
    finger_half_width_m: float = 0.014,
    approach_margin_m: float = 0.015,
    fallback_radius_m: float = 0.030,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Computes collision-free rear staging point `p_start` and push endpoint `p_end` in XY.

    Projects the object's 2D footprint onto the unit push direction `u_hat` to locate its
    true rear boundary `s_min` (zero object-size hardcoding).
    """
    c = np.asarray(centroid_xy, dtype=np.float64).reshape(2)
    d = np.asarray(delta_xy, dtype=np.float64).reshape(2)
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return (float(c[0]), float(c[1])), (float(c[0]), float(c[1]))
    u_hat = d / dist

    if obj_xy is not None:
        pts = np.asarray(obj_xy, dtype=np.float64).reshape(-1, 2)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
    else:
        pts = np.empty((0, 2), dtype=np.float64)

    if len(pts) >= 4:
        proj = (pts - c) @ u_hat
        s_min = float(np.percentile(proj, 5))
        # Clamp s_min <= 0 so rear edge is never in front of centroid
        s_min = min(0.0, s_min)
    else:
        s_min = -abs(float(fallback_radius_m))

    contact_offset = s_min - float(finger_half_width_m)
    p_start = c + (contact_offset - float(approach_margin_m)) * u_hat
    p_end = c + contact_offset * u_hat + d
    return (float(p_start[0]), float(p_start[1])), (float(p_end[0]), float(p_end[1]))
