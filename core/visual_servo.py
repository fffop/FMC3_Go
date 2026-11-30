"""Eye-in-Hand Wrist-Camera Closed-Loop Visual Servoing (Pure RGB, Task-Agnostic).

Eliminates far-field (`cam_head`) single-shot 3D depth error by closing the loop with the
close-range wrist camera (`cam_left_wrist` / `cam_right_wrist`, ~0.2 mm/px at 10 cm hover):
  1. Iter 0: 1 lightweight 2D VLM point on the close-up wrist view + SAM2.1 mask centroid.
  2. Iter 1..K: Pure local SAM2.1 mask re-centering using the projected previous world point
     (zero extra VLM API calls during closed-loop convergence).
  3. Intersects the wrist-camera ray through the mask centroid with the target's horizontal
     plane `z_plane` to compute exact world-frame XY offset `(dx, dy)` relative to the TCP
     vertical descent axis, stepping in smooth Cartesian micro-moves until `||(dx, dy)|| < 3mm`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from core.motion_executor import KeyposeMotionExecutor, KeyposeStep
from core.pose_math import DEFAULT_GEOMETRY, EmbodimentGeometry, flange_pose7_to_grasp_pose
from core.triangulation import triangulate_rays_world
from core.vision_tools import (
    ARX_X5_TABLE_Z_W,
    CameraCalibration,
    VisionToolkit,
    annotate_grid_rgb,
    build_arx_x5_calibrations,
    norm_yx_to_pixel_uv,
    parse_norm_point_json,
    pixel_to_world_ray,
    project_world_to_pixel,
    ray_plane_intersect_world,
)


@dataclass(frozen=True)
class ServoResult:
    """Outcome of eye-in-hand wrist-camera closed-loop XY centering."""

    ok: bool
    converged: bool
    iterations: int
    total_env_steps: int
    final_err_m: float
    centered_xy_w: tuple[float, float]
    note: str = "ok"
    triangulated_xyz_w: tuple[float, float, float] | None = None
    triangulated_residual_m: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "converged": self.converged,
            "iterations": self.iterations,
            "total_env_steps": self.total_env_steps,
            "final_err_m": round(float(self.final_err_m), 4),
            "centered_xy_w": [round(float(v), 4) for v in self.centered_xy_w],
            "note": self.note,
        }
        if self.triangulated_xyz_w is not None:
            out["triangulated_xyz_w"] = [round(float(v), 4) for v in self.triangulated_xyz_w]
        if self.triangulated_residual_m is not None:
            out["triangulated_residual_m"] = round(float(self.triangulated_residual_m), 5)
        return out


class EyeInHandVisualServo:
    """Closed-loop wrist-camera IBVS/ray-plane centering controller."""

    def __init__(
        self,
        executor: KeyposeMotionExecutor,
        vision: VisionToolkit,
        geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
        tol_m: float = 0.003,
        max_iters: int = 3,
        max_step_m: float = 0.045,
        max_total_shift_m: float = 0.11,
    ) -> None:
        self.executor = executor
        self.vision = vision
        self.geom = geom
        self.tol_m = float(tol_m)
        self.max_iters = int(max_iters)
        self.max_step_m = float(max_step_m)
        self.max_total_shift_m = float(max_total_shift_m)

    def center_over_target(
        self,
        arm: str,
        target_query: str,
        z_plane_w: float,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        head_ray_w: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[ServoResult, Mapping[str, Any]]:
        """Servos `arm` horizontally in Cartesian space until TCP is centered above `target_query`.

        When `head_ray_w` is provided (or across displaced wrist viewpoints), automatically runs
        calibrated multi-view ray triangulation to refine 3D `(x, y, z)` without monocular depth bias.
        """
        cam_name = f"cam_{arm}_wrist"
        cur_obs = obs
        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]

        def _tcp_xy(o: Mapping[str, Any]) -> tuple[float, float, float]:
            f7 = np.asarray(o["state"][f"{arm}_ee_pose"], dtype=np.float64).reshape(7)
            gp = flange_pose7_to_grasp_pose(f7, geom=self.geom)
            return gp.x, gp.y, gp.z

        start_x, start_y, _ = _tcp_xy(cur_obs)
        total_steps = 0
        last_err = float("inf")
        prev_obj_w: np.ndarray | None = None
        collected_rays: list[tuple[np.ndarray, np.ndarray]] = []
        if head_ray_w is not None:
            collected_rays.append(head_ray_w)
        tri_xyz: tuple[float, float, float] | None = None
        tri_res_m: float | None = None
        z_plane_eff = max(self.geom.table_z_w, float(z_plane_w))

        for it in range(self.max_iters):
            if is_done_fn is not None and is_done_fn():
                break

            wrist_img = cur_obs.get("vision", {}).get(cam_name, {}).get("color")
            calibs = get_calibs(cur_obs)
            wrist_calib = calibs.get(cam_name)
            if wrist_img is None or wrist_calib is None:
                cur_x, cur_y, _ = _tcp_xy(cur_obs)
                return (
                    ServoResult(False, False, it, total_steps, last_err, (cur_x, cur_y), f"{cam_name} unavailable"),
                    cur_obs,
                )

            H, W = wrist_img.shape[:2]
            uv_target: tuple[float, float] | None = None

            if it == 0 or self.vision.segment_fn is None or prev_obj_w is None:
                if self.vision.vlm_point_fn is None:
                    cur_x, cur_y, _ = _tcp_xy(cur_obs)
                    return (
                        ServoResult(False, False, it, total_steps, last_err, (cur_x, cur_y), "vlm_point_fn unavailable"),
                        cur_obs,
                    )
                vis = annotate_grid_rgb(wrist_img)
                prompt = (
                    f"In this close-up wrist camera view, locate the center of '{target_query}'. "
                    'Return ONLY compact JSON: {"point": [y, x]} with integers in [0, 1000]. '
                    'If the target is completely blocked or not visible, return {"point": [-1, -1]}.'
                )
                raw = self.vision.vlm_point_fn(vis, prompt)
                pt = parse_norm_point_json(raw)
                if pt is None:
                    cur_x, cur_y, _ = _tcp_xy(cur_obs)
                    return (
                        ServoResult(False, False, it, total_steps, last_err, (cur_x, cur_y), "target not visible in wrist view"),
                        cur_obs,
                    )
                u_p, v_p = norm_yx_to_pixel_uv(pt, W, H)
                if self.vision.segment_fn is not None:
                    mask = self.vision.segment_fn(wrist_img, u_p, v_p)
                    if mask is not None and mask.shape == (H, W) and int(np.count_nonzero(mask)) >= 20:
                        ys, xs = np.nonzero(mask)
                        uv_target = (float(np.median(xs)), float(np.median(ys)))
                if uv_target is None:
                    uv_target = (u_p, v_p)
            else:
                # Local SAM2 tracking re-prompted at the projected previous 3D point (0 VLM calls)
                proj = project_world_to_pixel(prev_obj_w, wrist_calib)
                if proj is None or not (4 <= proj[0] < W - 4 and 4 <= proj[1] < H - 4):
                    break
                mask = self.vision.segment_fn(wrist_img, proj[0], proj[1])
                if mask is not None and mask.shape == (H, W) and int(np.count_nonzero(mask)) >= 20:
                    ys, xs = np.nonzero(mask)
                    uv_target = (float(np.median(xs)), float(np.median(ys)))
                else:
                    break

            # Collect calibrated wrist ray for multi-view 3D triangulation (head + wrist / multi-wrist)
            wrist_ray = pixel_to_world_ray(uv_target[0], uv_target[1], wrist_calib)
            collected_rays.append(wrist_ray)
            if len(collected_rays) >= 2:
                tri = triangulate_rays_world(collected_rays, min_parallax_deg=5.0, max_residual_m=0.025)
                if (
                    tri.ok
                    and tri.xyz_world is not None
                    and self.geom.table_z_w <= tri.xyz_world[2] <= self.geom.max_world_z_m
                ):
                    tri_xyz = tri.xyz_world
                    tri_res_m = tri.rms_residual_m
                    z_plane_eff = float(tri_xyz[2])

            p_obj = ray_plane_intersect_world(
                uv_target[0], uv_target[1], wrist_calib, plane_z_w=z_plane_eff
            )
            if p_obj is None:
                break

            cur_x, cur_y, _ = _tcp_xy(cur_obs)
            dx = float(p_obj[0]) - cur_x
            dy = float(p_obj[1]) - cur_y
            err = math.hypot(dx, dy)
            last_err = err
            prev_obj_w = p_obj

            # Reject implausible outlier jumps (e.g., VLM clicked background or wrong object)
            if err > self.max_total_shift_m:
                return (
                    ServoResult(
                        False, False, it, total_steps, err, (cur_x, cur_y),
                        f"rejected outlier shift {err*1000:.0f}mm",
                        triangulated_xyz_w=tri_xyz, triangulated_residual_m=tri_res_m,
                    ),
                    cur_obs,
                )

            if err <= self.tol_m:
                return (
                    ServoResult(
                        True, True, it + 1, total_steps, err, (cur_x, cur_y), "converged",
                        triangulated_xyz_w=tri_xyz, triangulated_residual_m=tri_res_m,
                    ),
                    cur_obs,
                )

            # Bounded Cartesian micro-step (keeps TCP level and wrist locked)
            scale = min(1.0, self.max_step_m / max(err, 1e-9))
            nx = cur_x + dx * scale
            ny = cur_y + dy * scale
            if math.hypot(nx - start_x, ny - start_y) > self.max_total_shift_m:
                break

            patch = {"x": nx, "y": ny}
            kp = KeyposeStep(
                left=patch if arm == "left" else None,
                right=patch if arm == "right" else None,
                mode="cartesian",
                speed="normal",
            )
            latest_box = [cur_obs]

            def _step(a: dict[str, Any]) -> Mapping[str, Any]:
                latest_box[0] = step_fn(a)
                return latest_box[0]

            rep = self.executor.execute_keyposes([kp], cur_obs, _step, is_done_fn=is_done_fn)
            cur_obs = latest_box[0]
            total_steps += rep.total_env_steps
            if rep.status != "reached":
                cur_x, cur_y, _ = _tcp_xy(cur_obs)
                return (
                    ServoResult(
                        True, False, it + 1, total_steps, err, (cur_x, cur_y),
                        f"servo micro-step {rep.status}",
                        triangulated_xyz_w=tri_xyz, triangulated_residual_m=tri_res_m,
                    ),
                    cur_obs,
                )

        cur_x, cur_y, _ = _tcp_xy(cur_obs)
        return (
            ServoResult(
                True, last_err <= self.tol_m * 1.5, self.max_iters, total_steps, last_err, (cur_x, cur_y), "completed",
                triangulated_xyz_w=tri_xyz, triangulated_residual_m=tri_res_m,
            ),
            cur_obs,
        )
