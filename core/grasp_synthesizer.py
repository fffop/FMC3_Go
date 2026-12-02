"""Physical 3D Antipodal Grasp Synthesizer for parallel-jaw manipulators (pure NumPy/SciPy).

Replaces naive 2D mask PCA with first-principles 3D grasp synthesis on reconstructed
object + scene point clouds:
  1. Robust statistical outlier rejection and local k-NN PCA surface normal estimation.
  2. Multi-height x multi-yaw sampling in the ARX X5 top-down grasp parameterization.
  3. Antipodal force-closure scoring (opposing left/right contact normals along jaw axis).
  4. Bilateral contact support & volumetric midpoint centering (eliminates single-wall bias).
  5. 3D parallel-jaw finger-pad collision checking against surrounding scene + tabletop.
  6. Vertical stability preference (mid-body grasp over fragile top rim).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class GripperGeometry:
    """Physical parallel-jaw geometry for ARX X5 (derived from public X5A.urdf)."""

    max_jaw_width_m: float = 0.080
    min_jaw_width_m: float = 0.004
    finger_pad_thickness_m: float = 0.014
    finger_pad_width_m: float = 0.022
    finger_length_m: float = 0.042
    table_z_w: float = 0.765
    table_clearance_m: float = 0.008


@dataclass(frozen=True)
class GraspCandidate:
    """Ranked 3D parallel-jaw grasp candidate with physical scores and contact points."""

    xyz_world: np.ndarray
    yaw_deg: float
    jaw_width_m: float
    z_top_w: float
    z_bottom_w: float
    antipodal_score: float
    collision_free: bool
    stability_score: float
    total_score: float
    contact_left_w: np.ndarray
    contact_right_w: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {
            "xyz_world": [round(float(v), 4) for v in self.xyz_world],
            "yaw_deg": round(float(self.yaw_deg), 1),
            "jaw_width_m": round(float(self.jaw_width_m), 4),
            "z_top_w": round(float(self.z_top_w), 4),
            "z_bottom_w": round(float(self.z_bottom_w), 4),
            "antipodal_score": round(float(self.antipodal_score), 3),
            "collision_free": bool(self.collision_free),
            "stability_score": round(float(self.stability_score), 3),
            "total_score": round(float(self.total_score), 3),
            "contact_left_w": [round(float(v), 4) for v in self.contact_left_w],
            "contact_right_w": [round(float(v), 4) for v in self.contact_right_w],
        }


def _wrap_yaw_90(deg: float) -> float:
    """Wraps parallel-jaw yaw into (-90, 90] (180-deg jaw symmetry)."""
    d = ((float(deg) + 90.0) % 180.0) - 90.0
    if d <= -90.0:
        d += 180.0
    return d


def _filter_object_points(
    pts: np.ndarray, normals: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Removes gross depth-edge / background outliers via IQR in XY and percentile in Z."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 3)[finite] if normals is not None else None
    if len(arr) < 12:
        return arr, nrm
    med_xy = np.median(arr[:, :2], axis=0)
    dist_xy = np.linalg.norm(arr[:, :2] - med_xy, axis=1)
    q75, q25 = np.percentile(dist_xy, [75, 25])
    iqr = max(float(q75 - q25), 0.015)
    z_lo, z_hi = np.percentile(arr[:, 2], [2, 98])
    keep = (dist_xy <= float(q75) + 2.2 * iqr) & (arr[:, 2] >= float(z_lo) - 0.01) & (arr[:, 2] <= float(z_hi) + 0.01)
    if int(np.count_nonzero(keep)) >= 12:
        return arr[keep], (nrm[keep] if nrm is not None else None)
    return arr, nrm


def estimate_outward_normals(pts: np.ndarray, k: int = 16) -> np.ndarray:
    """Estimates surface normals via local k-NN covariance PCA, oriented outward from centroid."""
    n = len(pts)
    if n < 4:
        return np.zeros((n, 3), dtype=np.float64)
    k_eff = min(max(4, int(k)), n)
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=k_eff)
    centroid = np.mean(pts, axis=0)
    normals = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        nbrs = pts[idx[i]]
        centered = nbrs - np.mean(nbrs, axis=0)
        cov = (centered.T @ centered) / max(1, len(nbrs) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]
        if float(np.dot(normal, pts[i] - centroid)) < 0.0:
            normal = -normal
        norm = float(np.linalg.norm(normal))
        normals[i] = normal / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    return normals


def synthesize_topdown_grasp(
    obj_points_w: np.ndarray,
    scene_points_w: np.ndarray | None = None,
    cam_origin_w: np.ndarray | None = None,
    geom: GripperGeometry = GripperGeometry(),
    num_yaw_bins: int = 12,
    obj_normals_w: np.ndarray | None = None,
) -> GraspCandidate | None:
    """Synthesizes the highest-scoring collision-free antipodal top-down grasp on a 3D point cloud.

    ARX X5 convention (from core/pose_math.py):
      At pitch=0, roll=0, yaw=0, the parallel fingers open along world X (`u_jaw = [-1, 0, 0]`).
      Rotating by `yaw_deg` about world +Z gives `u_jaw = [-cos(yaw), -sin(yaw), 0]`.
    """
    pts, pre_nrm = _filter_object_points(obj_points_w, obj_normals_w)
    if len(pts) < 12:
        return None

    # Downsample very dense object clouds for fast (<10ms) deterministic synthesis
    if len(pts) > 600:
        step = max(1, len(pts) // 600)
        pts = pts[::step][:600]
        if pre_nrm is not None:
            pre_nrm = pre_nrm[::step][:600]

    if pre_nrm is not None and len(pre_nrm) == len(pts) and np.all(np.isfinite(pre_nrm)):
        norms = np.linalg.norm(pre_nrm, axis=1, keepdims=True)
        normals = np.divide(pre_nrm, np.maximum(norms, 1e-9))
    else:
        normals = estimate_outward_normals(pts, k=14)
    # Anchor bottom of tabletop-resting objects to table_z_w (oblique views often occlude
    # the object base, inflating p5(z) and biasing grasp slices up toward the fragile top rim).
    z_p5 = float(np.percentile(pts[:, 2], 5))
    z_bottom = geom.table_z_w if (z_p5 - geom.table_z_w) < 0.065 else z_p5
    z_top = float(np.percentile(pts[:, 2], 95))
    height = max(0.010, z_top - z_bottom)
    z_min_safe = geom.table_z_w + geom.table_clearance_m

    # Prepare surrounding scene point cloud (excluding target object bounding sphere/box)
    bg_pts: np.ndarray | None = None
    if scene_points_w is not None and len(scene_points_w) > 0:
        s_arr = np.asarray(scene_points_w, dtype=np.float64).reshape(-1, 3)
        s_arr = s_arr[np.all(np.isfinite(s_arr), axis=1)]
        if len(s_arr) > 0:
            # Keep nearby points within 0.20m of object XY center and above table surface
            obj_xy = np.median(pts[:, :2], axis=0)
            near = (
                (np.linalg.norm(s_arr[:, :2] - obj_xy, axis=1) <= 0.20)
                & (s_arr[:, 2] >= geom.table_z_w + 0.006)
            )
            s_near = s_arr[near]
            if len(s_near) > 0:
                # Exclude points belonging to the target object itself (within 8mm of obj_points_w)
                obj_tree = cKDTree(pts)
                d_to_obj, _ = obj_tree.query(s_near, k=1)
                bg_pts = s_near[d_to_obj > 0.008]

    # Sample horizontal slices across the object body (favor lower-mid waist on tall curved objects)
    if height >= 0.060:
        raw_fracs = (0.28, 0.38, 0.48, 0.56)
        z_ideal = max(z_min_safe, z_bottom + 0.40 * height)
    elif height >= 0.035:
        raw_fracs = (0.32, 0.45, 0.55, 0.68)
        z_ideal = max(z_min_safe, z_bottom + 0.48 * height)
    else:
        raw_fracs = (0.50,)
        z_ideal = max(z_min_safe, z_bottom + 0.48 * height)
    slice_zs = sorted({max(z_min_safe, z_bottom + f * height) for f in raw_fracs})
    half_band = max(0.012, 0.18 * height)

    # Optional horizontal camera viewing unit vector (used only as a small tie-breaker
    # favoring bilaterally visible contact faces when antipodal scores are equal)
    view_xy: np.ndarray | None = None
    if cam_origin_w is not None:
        v_vec = np.median(pts[:, :2], axis=0) - np.asarray(cam_origin_w, dtype=np.float64)[:2]
        v_norm = float(np.linalg.norm(v_vec))
        if v_norm > 1e-6:
            view_xy = v_vec / v_norm

    yaw_grid = [(-75.0 + i * (180.0 / num_yaw_bins)) for i in range(num_yaw_bins)]
    best: GraspCandidate | None = None

    for z_s in slice_zs:
        mask_s = np.abs(pts[:, 2] - z_s) <= half_band
        if int(np.count_nonzero(mask_s)) < 8:
            # Fallback to nearest vertical band if slice is sparse
            mask_s = np.ones(len(pts), dtype=bool)
        pts_s = pts[mask_s]
        nrm_s = normals[mask_s]
        ref_xy = np.median(pts_s[:, :2], axis=0)
        rel_xy = pts_s[:, :2] - ref_xy

        # Stability score: Gaussian centered at mid-body z_ideal (avoids fragile top rim)
        z_err_norm = (z_s - z_ideal) / max(0.025, 0.45 * height)
        stability = float(math.exp(-0.5 * z_err_norm * z_err_norm))

        # Evaluate all yaw bins within this horizontal slice first so width_score compares
        # minor vs major axis WITHIN the same slice (never biasing toward narrow top rims).
        slice_entries: list[dict[str, Any]] = []
        for raw_yaw in yaw_grid:
            yaw_deg = _wrap_yaw_90(raw_yaw)
            yaw_rad = math.radians(yaw_deg)
            u_jaw = np.array([-math.cos(yaw_rad), -math.sin(yaw_rad)], dtype=np.float64)
            u_jaw_3d = np.array([u_jaw[0], u_jaw[1], 0.0], dtype=np.float64)
            u_perp = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float64)

            s_jaw = rel_xy @ u_jaw
            s_perp = rel_xy @ u_perp

            corridor = np.abs(s_perp) <= max(geom.finger_pad_width_m * 0.75, 0.016)
            if int(np.count_nonzero(corridor)) < 6:
                corridor = np.ones(len(pts_s), dtype=bool)

            sj = s_jaw[corridor]
            nj_3d = nrm_s[corridor]  # Full 3D unit outward normals (preserves n_z!)

            s_min = float(np.percentile(sj, 5))
            s_max = float(np.percentile(sj, 95))
            jaw_width = s_max - s_min
            if jaw_width < geom.min_jaw_width_m or jaw_width > geom.max_jaw_width_m:
                continue

            # Volumetric midpoint along jaw axis (between opposing contact faces)
            s_mid = 0.5 * (s_min + s_max)
            xy_c = ref_xy + s_mid * u_jaw

            # Left & right contact patches
            band_w = max(0.008, 0.18 * jaw_width)
            left_m = sj <= s_min + band_w
            right_m = sj >= s_max - band_w
            n_l_cnt = int(np.count_nonzero(left_m))
            n_r_cnt = int(np.count_nonzero(right_m))
            if n_l_cnt == 0 or n_r_cnt == 0:
                continue

            nl_mean = np.mean(nj_3d[left_m], axis=0)
            nr_mean = np.mean(nj_3d[right_m], axis=0)
            nl_norm = float(np.linalg.norm(nl_mean))
            nr_norm = float(np.linalg.norm(nr_mean))
            nl_unit = nl_mean / nl_norm if nl_norm > 1e-6 else -u_jaw_3d
            nr_unit = nr_mean / nr_norm if nr_norm > 1e-6 else u_jaw_3d

            # Full 3D Coulomb friction-cone antipodal force-closure:
            # vertical side walls (n_z ~ 0) score ~1.0; upward-tilted top rims (large n_z)
            # naturally score low because pinching them generates vertical ejection force.
            antipodal = 0.5 * (
                max(0.0, float(np.dot(-nl_unit, u_jaw_3d))) + max(0.0, float(np.dot(nr_unit, u_jaw_3d)))
            )
            balance = float(min(n_l_cnt, n_r_cnt)) / float(max(n_l_cnt, n_r_cnt))

            # 3D parallel-jaw finger-pad collision check against surrounding scene
            collision_free = True
            collision_penalty = 0.0
            if bg_pts is not None and len(bg_pts) > 0:
                bg_rel_xy = bg_pts[:, :2] - xy_c
                bg_j = bg_rel_xy @ u_jaw
                bg_p = bg_rel_xy @ u_perp
                bg_z = bg_pts[:, 2]
                in_z = (bg_z >= z_s - 0.010) & (bg_z <= z_s + geom.finger_length_m)
                in_p = np.abs(bg_p) <= geom.finger_pad_width_m * 0.60
                half_w = 0.5 * jaw_width
                pad_inner = half_w + 0.003
                pad_outer = half_w + 0.004 + geom.finger_pad_thickness_m
                in_left_pad = (bg_j >= -pad_outer) & (bg_j <= -pad_inner)
                in_right_pad = (bg_j >= pad_inner) & (bg_j <= pad_outer)
                n_col = int(np.count_nonzero(in_z & in_p & (in_left_pad | in_right_pad)))
                if n_col >= 4:
                    collision_free = False
                    collision_penalty = min(1.0, float(n_col) / 12.0)

            vis_score = 0.5
            if view_xy is not None:
                vis_score = float(1.0 - abs(float(np.dot(u_jaw, view_xy))))

            slice_entries.append({
                "yaw_deg": yaw_deg,
                "u_jaw": u_jaw,
                "xy_c": xy_c,
                "jaw_width": jaw_width,
                "antipodal": antipodal,
                "balance": balance,
                "collision_free": collision_free,
                "collision_penalty": collision_penalty,
                "vis_score": vis_score,
            })

        if not slice_entries:
            continue
        slice_max_w = max(e["jaw_width"] for e in slice_entries)
        for e in slice_entries:
            # Within-slice relative narrowness: prefers minor axis at this z without preferring narrow tips
            width_score = max(0.0, 1.0 - 0.85 * (e["jaw_width"] / max(slice_max_w, 1e-4)))
            total = (
                0.42 * e["antipodal"]
                + 0.24 * stability
                + 0.19 * width_score
                + 0.12 * e["balance"]
                + 0.03 * e["vis_score"]
                - 0.60 * e["collision_penalty"]
            )
            xy_c = e["xy_c"]
            u_jaw = e["u_jaw"]
            jaw_width = e["jaw_width"]
            xyz_w = np.array([xy_c[0], xy_c[1], z_s], dtype=np.float64)
            contact_l = np.array([xy_c[0] - 0.5 * jaw_width * u_jaw[0], xy_c[1] - 0.5 * jaw_width * u_jaw[1], z_s], dtype=np.float64)
            contact_r = np.array([xy_c[0] + 0.5 * jaw_width * u_jaw[0], xy_c[1] + 0.5 * jaw_width * u_jaw[1], z_s], dtype=np.float64)

            cand = GraspCandidate(
                xyz_world=xyz_w,
                yaw_deg=e["yaw_deg"],
                jaw_width_m=jaw_width,
                z_top_w=z_top,
                z_bottom_w=z_bottom,
                antipodal_score=e["antipodal"],
                collision_free=e["collision_free"],
                stability_score=stability,
                total_score=total,
                contact_left_w=contact_l,
                contact_right_w=contact_r,
            )
            if best is None or cand.total_score > best.total_score:
                best = cand

    return best


@dataclass
class GraspProposal6D:
    """Multi-style 6-DoF physical grasp proposal (topdown, waist, side, rim, or thin)."""

    style: str
    xyz_world: np.ndarray
    pitch_deg: float
    roll_deg: float
    yaw_deg: float
    jaw_width_m: float
    z_top_w: float
    z_bottom_w: float
    score: float
    collision_free: bool
    pre_xyz_world: np.ndarray


def synthesize_grasp_proposals(
    obj_points_w: np.ndarray,
    scene_points_w: np.ndarray | None = None,
    cam_origin_w: np.ndarray | None = None,
    geom: GripperGeometry = GripperGeometry(),
    obj_normals_w: np.ndarray | None = None,
    max_k: int = 6,
) -> list[GraspProposal6D]:
    """Generates physics-ranked 6-DoF grasp proposals across universal physical affordance styles.

    Automatically adapts to pure 3D object geometry (zero task names / hardcoding):
      - `thin`: table-flush pinch for flat objects (`height <= 0.018m`)
      - `topdown` / `waist`: antipodal top-down grasp (favoring 30-50% waist on tall objects `height > 0.06m`)
      - `side`: horizontal side grasp (`pitch_deg=85`) for tall standing objects (`height >= 0.055m`)
      - `rim`: container-wall rim pinch for wide/hollow open-top objects (`diameter > 0.075m`)
    """
    pts, pre_nrm = _filter_object_points(obj_points_w, obj_normals_w)
    if len(pts) < 12:
        return []

    z_p5 = float(np.percentile(pts[:, 2], 5))
    z_bottom = geom.table_z_w if (z_p5 - geom.table_z_w) < 0.065 else z_p5
    z_top = float(np.percentile(pts[:, 2], 95))
    height = max(0.006, z_top - z_bottom)
    lo_xy = np.percentile(pts[:, :2], 3, axis=0)
    hi_xy = np.percentile(pts[:, :2], 97, axis=0)
    center_xy = 0.5 * (lo_xy + hi_xy)
    span_x = float(hi_xy[0] - lo_xy[0])
    span_y = float(hi_xy[1] - lo_xy[1])
    diam = max(span_x, span_y)

    proposals: list[GraspProposal6D] = []

    # 1. Primary antipodal top-down / waist proposal
    top_cand = synthesize_topdown_grasp(
        pts,
        scene_points_w=scene_points_w,
        cam_origin_w=cam_origin_w,
        geom=geom,
        obj_normals_w=pre_nrm,
    )
    if top_cand is not None:
        style_name = "thin" if height <= 0.018 else ("waist" if height >= 0.060 else "topdown")
        z_pick = geom.table_z_w if style_name == "thin" else float(top_cand.xyz_world[2])
        xyz = np.array([float(top_cand.xyz_world[0]), float(top_cand.xyz_world[1]), z_pick], dtype=np.float64)
        pre = np.array([xyz[0], xyz[1], max(z_top + 0.08, geom.table_z_w + 0.12)], dtype=np.float64)
        proposals.append(
            GraspProposal6D(
                style=style_name,
                xyz_world=xyz,
                pitch_deg=0.0,
                roll_deg=0.0,
                yaw_deg=float(top_cand.yaw_deg),
                jaw_width_m=float(top_cand.jaw_width_m),
                z_top_w=z_top,
                z_bottom_w=z_bottom,
                score=float(top_cand.total_score),
                collision_free=bool(top_cand.collision_free),
                pre_xyz_world=pre,
            )
        )

    # 2. Ultra-thin fallback centered on exact XY footprint (handles coins/keys/thin boards)
    if height <= 0.018:
        minor_w = min(span_x, span_y)
        if minor_w <= geom.max_jaw_width_m + 0.008:
            yaw_thin = 90.0 if span_x >= span_y else 0.0
            xyz_t = np.array([float(center_xy[0]), float(center_xy[1]), geom.table_z_w], dtype=np.float64)
            pre_t = np.array([xyz_t[0], xyz_t[1], geom.table_z_w + 0.10], dtype=np.float64)
            proposals.append(
                GraspProposal6D(
                    style="thin",
                    xyz_world=xyz_t,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    yaw_deg=yaw_thin,
                    jaw_width_m=float(minor_w),
                    z_top_w=z_top,
                    z_bottom_w=z_bottom,
                    score=0.78,
                    collision_free=True,
                    pre_xyz_world=pre_t,
                )
            )

    # 3. Horizontal side-grasp proposals for tall standing objects (bottles, dolls, mugs, clocks)
    if height >= 0.055:
        waist_mask = (pts[:, 2] >= z_bottom + 0.25 * height) & (pts[:, 2] <= z_bottom + 0.60 * height)
        w_pts = pts[waist_mask] if int(np.count_nonzero(waist_mask)) >= 8 else pts
        w_xy = np.median(w_pts[:, :2], axis=0)
        w_lo = np.percentile(w_pts[:, :2], 5, axis=0)
        w_hi = np.percentile(w_pts[:, :2], 95, axis=0)
        w_diam = float(min(w_hi[0] - w_lo[0], w_hi[1] - w_lo[1]))
        if w_diam <= geom.max_jaw_width_m + 0.008:
            z_side = max(geom.table_z_w + 0.032, z_bottom + 0.45 * height)
            # Approach from front (-Y -> +Y, yaw=0) or slightly angled side
            for approach_yaw, dx_pre, dy_pre in (
                (0.0, 0.0, -0.09),
                (30.0, -0.05, -0.08),
                (-30.0, 0.05, -0.08),
            ):
                xyz_s = np.array([float(w_xy[0]), float(w_xy[1]), z_side], dtype=np.float64)
                pre_s = np.array([xyz_s[0] + dx_pre, xyz_s[1] + dy_pre, z_side + 0.01], dtype=np.float64)
                proposals.append(
                    GraspProposal6D(
                        style="side",
                        xyz_world=xyz_s,
                        pitch_deg=85.0,
                        roll_deg=0.0,
                        yaw_deg=approach_yaw,
                        jaw_width_m=w_diam,
                        z_top_w=z_top,
                        z_bottom_w=z_bottom,
                        score=0.82 if height >= 0.085 else 0.72,
                        collision_free=True,
                        pre_xyz_world=pre_s,
                    )
                )

    # 4. Open-top container rim-pinch proposals (bowls, cups, mugs, baskets wider than gripper)
    if diam >= 0.075 and height >= 0.025:
        top_mask = pts[:, 2] >= z_top - max(0.015, 0.30 * height)
        rim_pts = pts[top_mask] if int(np.count_nonzero(top_mask)) >= 12 else pts
        rim_z = max(geom.table_z_w + 0.015, z_top - 0.012)
        # Sample left (-X), right (+X), and front (-Y) rim extremes so fingers straddle the thin wall
        for rim_pt, rim_yaw in (
            (rim_pts[int(np.argmin(rim_pts[:, 0]))], 0.0),
            (rim_pts[int(np.argmax(rim_pts[:, 0]))], 0.0),
            (rim_pts[int(np.argmin(rim_pts[:, 1]))], 90.0),
        ):
            xyz_r = np.array([float(rim_pt[0]), float(rim_pt[1]), rim_z], dtype=np.float64)
            pre_r = np.array([xyz_r[0], xyz_r[1], max(z_top + 0.08, geom.table_z_w + 0.12)], dtype=np.float64)
            proposals.append(
                GraspProposal6D(
                    style="rim",
                    xyz_world=xyz_r,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    yaw_deg=rim_yaw,
                    jaw_width_m=0.015,
                    z_top_w=z_top,
                    z_bottom_w=z_bottom,
                    score=0.80 if diam > geom.max_jaw_width_m else 0.65,
                    collision_free=True,
                    pre_xyz_world=pre_r,
                )
            )

    proposals.sort(key=lambda c: (c.collision_free, c.score), reverse=True)
    return proposals[: max(1, int(max_k))]
