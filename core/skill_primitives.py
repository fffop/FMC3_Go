"""General-Purpose Closed-Loop Manipulation Skill Primitives (System 1).

Decouples high-level semantic reasoning (System 2 VLM) from low-level 6-DoF control &
eye-in-hand alignment (System 1):
  1. `pick_object`: coarse cam_head locate -> hover -> eye-in-hand cam_wrist IBVS centering
     (< 3mm XY) -> slow vertical descent -> grasp -> vertical lift + proprioceptive check.
  2. `place_object`: coarse cam_head locate -> orientation-preserving TCP transit at safe
     clearance -> optional wrist servo -> slow descent -> release + vertical retract.
  3. `push_or_slide`: locate -> approach -> controlled linear Cartesian contact motion -> retract.

100% task-agnostic (zero task names, zero hardcoded object priors; all state wiped on reset()).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from core.motion_executor import KeyposeMotionExecutor, KeyposeStep
from core.pose_math import (
    DEFAULT_GEOMETRY,
    EmbodimentGeometry,
    GraspPose,
    flange_pose7_to_grasp_pose,
    grasp_pose_to_flange_pose7,
    validate_grasp_pose,
)
from core.shape_align import compute_push_staging_xy
from core.triangulation import triangulate_rays_world
from core.vision_tools import (
    CameraCalibration,
    VisionToolkit,
    annotate_grid_rgb,
    build_arx_x5_calibrations,
    norm_yx_to_pixel_uv,
    parse_norm_point_json,
    pixel_to_world_ray,
)
from core.visual_servo import EyeInHandVisualServo


@dataclass(frozen=True)
class SkillConfig:
    """Universal relative geometric clearances for closed-loop manipulation skills."""

    min_table_clearance_m: float = 0.012
    top_rim_inset_m: float = 0.010
    hover_clearance_m: float = 0.10
    min_hover_clearance_m: float = 0.025
    transit_clearance_m: float = 0.075
    min_transit_clearance_m: float = 0.030
    default_place_clearance_m: float = 0.010
    default_held_bottom_offset_m: float = 0.025
    max_held_bottom_offset_m: float = 0.080
    ik_search_step_m: float = 0.025
    neutral_yaw_tol_deg: float = 5.0
    push_finger_half_width_m: float = 0.014
    push_approach_margin_m: float = 0.015


class ManipulationSkills:
    """Stateless-across-episodes closed-loop manipulation skill engine."""

    def __init__(
        self,
        executor: KeyposeMotionExecutor,
        vision: VisionToolkit,
        servo: EyeInHandVisualServo,
        geom: EmbodimentGeometry = DEFAULT_GEOMETRY,
        cfg: SkillConfig = SkillConfig(),
    ) -> None:
        self.executor = executor
        self.vision = vision
        self.servo = servo
        self.geom = geom
        self.cfg = cfg
        # Ephemeral per-episode proprioceptive height offset of currently held object (wiped on reset)
        self._held_bottom_offset_m: dict[str, float] = {
            "left": cfg.default_held_bottom_offset_m,
            "right": cfg.default_held_bottom_offset_m,
        }

    def reset(self) -> None:
        self._held_bottom_offset_m = {
            "left": self.cfg.default_held_bottom_offset_m,
            "right": self.cfg.default_held_bottom_offset_m,
        }

    def _locate_coarse(
        self,
        query: str,
        obs: Mapping[str, Any],
        calibs: Mapping[str, CameraCalibration],
        plane_z_w: float | None = None,
    ) -> Any:
        pz = self.geom.table_z_w if plane_z_w is None else float(plane_z_w)
        views_rgb = {
            c: obs["vision"][c]["color"]
            for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            if c in obs.get("vision", {}) and obs["vision"][c].get("color") is not None
        }
        if self.vision.multiview_fn is not None and len(views_rgb) >= 1:
            return self.vision.locate_3d_multiview(views_rgb, calibs, query, plane_z_w=pz)
        head_img = obs.get("vision", {}).get("cam_head", {}).get("color")
        return self.vision.locate_on_plane(head_img, query, calib=calibs.get("cam_head"), plane_z_w=pz)

    def _find_reachable_clearance_pose(
        self,
        arm: str,
        x: float,
        y: float,
        z_preferred: float,
        z_min: float,
        preferred_yaw: float,
        obs: Mapping[str, Any],
    ) -> tuple[float, float]:
        """Searches via planner.solve_ik (1ms pure kinematics) for the highest IK-reachable
        clearance height in [z_min, z_preferred] without hardcoding an upper z cap."""
        cur_q = np.asarray(obs["state"][f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
        z_hi = min(self.geom.max_world_z_m, max(z_preferred, z_min))
        n_steps = max(1, int(round((z_hi - z_min) / max(self.cfg.ik_search_step_m, 1e-3))))
        z_cands = [z_hi - i * ((z_hi - z_min) / n_steps) for i in range(n_steps + 1)]
        yaw_cands = [preferred_yaw] if abs(preferred_yaw) < self.cfg.neutral_yaw_tol_deg else [preferred_yaw, 0.0]

        for yaw_c in yaw_cands:
            for z_c in z_cands:
                gp = GraspPose(x=x, y=y, z=z_c, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_c)
                ok, _ = validate_grasp_pose(arm, gp, geom=self.geom)
                if not ok:
                    continue
                f7 = grasp_pose_to_flange_pose7(gp, geom=self.geom)
                if self.executor.planner.solve_ik(arm, cur_q, f7) is not None:
                    return float(z_c), float(yaw_c)
        return float(z_preferred), float(preferred_yaw)

    def _run_kps(
        self,
        steps: list[KeyposeStep],
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None,
    ) -> tuple[Any, Mapping[str, Any]]:
        box = [obs]

        def _tracked(a: dict[str, Any]) -> Mapping[str, Any]:
            box[0] = step_fn(a)
            return box[0]

        rep = self.executor.execute_keyposes(steps, obs, _tracked, is_done_fn=is_done_fn)
        return rep, box[0]

    def pick_object(
        self,
        arm: str,
        target_query: str,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        yaw_deg: float | None = None,
        grasp_z_offset_m: float = 0.0,
        use_wrist_servo: bool = True,
        approx_xyz: list[float] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """Coarse-to-fine closed-loop pick with eye-in-hand wrist centering, triangulation & lift verification."""
        if arm not in ("left", "right"):
            return {"ok": False, "status": "invalid_arm", "reason": f"Invalid arm: {arm!r}"}, obs

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        cur_obs = obs
        calibs = get_calibs(cur_obs)
        total_steps = 0

        # 1. Coarse 3D localization (or use caller-provided approx_xyz e.g. from active_measure)
        loc = None
        if approx_xyz is not None and len(approx_xyz) == 3:
            x0, y0, z0 = (float(approx_xyz[0]), float(approx_xyz[1]), float(approx_xyz[2]))
            z_top = z0 + self.cfg.top_rim_inset_m
            use_yaw = float(yaw_deg) if yaw_deg is not None else 0.0
            coarse_xyz_list = [round(x0, 4), round(y0, 4), round(z0, 4)]
        else:
            loc = self._locate_coarse(target_query, cur_obs, calibs)
            if not loc.ok or loc.xyz_world is None:
                return {
                    "ok": False,
                    "status": "locate_failed",
                    "arm": arm,
                    "target": target_query,
                    "reason": loc.note or "Failed to locate target in cam_head",
                }, cur_obs
            x0, y0, z0 = loc.xyz_world
            z_top = float(loc.z_top_w) if loc.z_top_w is not None else float(z0)
            use_yaw = float(yaw_deg) if yaw_deg is not None else float(loc.recommended_grasp_yaw_deg or 0.0)
            coarse_xyz_list = [round(float(v), 4) for v in loc.xyz_world]

        z_grasp = max(
            self.geom.table_z_w + self.cfg.min_table_clearance_m,
            min(z_top - self.cfg.top_rim_inset_m, float(z0)) + float(grasp_z_offset_m),
        )
        z_hover_pref = z_top + self.cfg.hover_clearance_m
        z_hover_min = z_top + self.cfg.min_hover_clearance_m
        z_hover, use_yaw = self._find_reachable_clearance_pose(
            arm, x0, y0, z_hover_pref, z_hover_min, use_yaw, cur_obs
        )

        # 2. Coarse move to hover above target with open gripper
        hover_patch = {"x": x0, "y": y0, "z": z_hover, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": use_yaw}
        kp_hover = KeyposeStep(
            left=hover_patch if arm == "left" else None,
            right=hover_patch if arm == "right" else None,
            left_gripper=1.0 if arm == "left" else None,
            right_gripper=1.0 if arm == "right" else None,
            mode="joint",
            speed="normal",
            gripper_dwell_steps=3,
        )
        rep_h, cur_obs = self._run_kps([kp_hover], cur_obs, step_fn, is_done_fn)
        total_steps += rep_h.total_env_steps
        if rep_h.status != "reached":
            return {
                "ok": False,
                "status": rep_h.status,
                "stage": "coarse_hover",
                "arm": arm,
                "target": target_query,
                "total_env_steps": total_steps,
                "reason": rep_h.reason,
            }, cur_obs

        # 3. Close-range eye-in-hand wrist-camera visual servoing (< 3mm XY centering)
        # Project wrist rays onto the visible upper-mid body plane 0.5*(z_grasp + z_top),
        # and fuse with head-camera ray for calibrated two-view 3D triangulation.
        head_ray_w: tuple[np.ndarray, np.ndarray] | None = None
        head_calib = calibs.get("cam_head")
        if head_calib is not None and loc is not None and getattr(loc, "point_norm_yx", None) is not None:
            u_h, v_h = norm_yx_to_pixel_uv(loc.point_norm_yx, head_calib.width, head_calib.height)
            head_ray_w = pixel_to_world_ray(u_h, v_h, head_calib)

        servo_info: dict[str, Any] = {"skipped": True}
        if use_wrist_servo and not (is_done_fn is not None and is_done_fn()):
            s_res, cur_obs = self.servo.center_over_target(
                arm=arm,
                target_query=target_query,
                z_plane_w=0.5 * (z_grasp + z_top),
                obs=cur_obs,
                step_fn=step_fn,
                is_done_fn=is_done_fn,
                calibs_fn=get_calibs,
                head_ray_w=head_ray_w,
            )
            total_steps += s_res.total_env_steps
            # If target was cropped out of close-up wrist FOV, step up to widen FOV and retry once
            if (
                not s_res.ok
                and "not visible" in s_res.note
                and not (is_done_fn is not None and is_done_fn())
            ):
                z_wider, _ = self._find_reachable_clearance_pose(
                    arm, x0, y0, z_hover + 0.06, z_hover + 0.02, use_yaw, cur_obs
                )
                if z_wider > z_hover + 0.015:
                    kp_up = KeyposeStep(
                        left={"z": z_wider} if arm == "left" else None,
                        right={"z": z_wider} if arm == "right" else None,
                        mode="cartesian",
                        speed="normal",
                    )
                    rep_up, cur_obs = self._run_kps([kp_up], cur_obs, step_fn, is_done_fn)
                    total_steps += rep_up.total_env_steps
                    if rep_up.status == "reached":
                        z_hover = z_wider
                        s_res, cur_obs = self.servo.center_over_target(
                            arm=arm,
                            target_query=target_query,
                            z_plane_w=0.5 * (z_grasp + z_top),
                            obs=cur_obs,
                            step_fn=step_fn,
                            is_done_fn=is_done_fn,
                            calibs_fn=get_calibs,
                            head_ray_w=head_ray_w,
                        )
                        total_steps += s_res.total_env_steps

            servo_info = s_res.as_dict()
            # Fuse high-confidence calibrated two-view triangulated Z into z_grasp
            if (
                approx_xyz is None
                and s_res.triangulated_xyz_w is not None
                and s_res.triangulated_residual_m is not None
                and s_res.triangulated_residual_m <= 0.02
            ):
                tri_z = float(s_res.triangulated_xyz_w[2])
                z_grasp = max(
                    self.geom.table_z_w + self.cfg.min_table_clearance_m,
                    tri_z + float(grasp_z_offset_m),
                )

        # 4. Slow straight-line Cartesian descent -> close -> dwell -> vertical lift
        kp_desc = KeyposeStep(
            left={"z": z_grasp} if arm == "left" else None,
            right={"z": z_grasp} if arm == "right" else None,
            mode="cartesian",
            speed="slow",
        )
        kp_close = KeyposeStep(
            left_gripper=0.0 if arm == "left" else None,
            right_gripper=0.0 if arm == "right" else None,
            mode="cartesian",
            speed="slow",
            gripper_dwell_steps=8,
        )
        kp_lift = KeyposeStep(
            left={"z": z_hover} if arm == "left" else None,
            right={"z": z_hover} if arm == "right" else None,
            left_gripper=0.0 if arm == "left" else None,
            right_gripper=0.0 if arm == "right" else None,
            mode="cartesian",
            speed="normal",
        )
        rep_g, cur_obs = self._run_kps([kp_desc, kp_close, kp_lift], cur_obs, step_fn, is_done_fn)
        total_steps += rep_g.total_env_steps

        contact = rep_g.gripper_contact.get(arm, "unknown")
        picked_ok = (rep_g.status == "reached") and (contact == "holding")
        if picked_ok:
            self._held_bottom_offset_m[arm] = max(
                self.cfg.min_table_clearance_m,
                min(self.cfg.max_held_bottom_offset_m, z_grasp - self.geom.table_z_w),
            )

        return {
            "ok": picked_ok,
            "status": "picked" if picked_ok else ("grasp_missed" if contact == "closed_empty" else rep_g.status),
            "arm": arm,
            "target": target_query,
            "coarse_xyz_world": coarse_xyz_list,
            "z_grasp": round(z_grasp, 4),
            "yaw_deg": round(use_yaw, 1),
            "wrist_servo": servo_info,
            "gripper_contact": rep_g.gripper_contact,
            "final_grippers": rep_g.final_grippers,
            "grasp_events": rep_g.grasp_events,
            "total_env_steps": total_steps,
            "reason": "ok" if picked_ok else (
                f"gripper empty after lift (contact={contact}, g={rep_g.final_grippers.get(arm)})"
                if rep_g.status == "reached"
                else rep_g.reason
            ),
        }, cur_obs

    def place_object(
        self,
        arm: str,
        target_query: str,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        z_offset_m: float = 0.01,
        yaw_deg: float | None = None,
        release: bool = True,
        use_wrist_servo: bool = False,
        target_xyz: list[float] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """Orientation-preserving closed-loop place above `target_query` (or explicit `target_xyz`)."""
        if arm not in ("left", "right"):
            return {"ok": False, "status": "invalid_arm", "reason": f"Invalid arm: {arm!r}"}, obs

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        cur_obs = obs
        calibs = get_calibs(cur_obs)
        total_steps = 0

        if target_xyz is not None and len(target_xyz) == 3:
            dx, dy, dz = (float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]))
            dest_z_top = dz
            dest_xyz_list = [round(dx, 4), round(dy, 4), round(dz, 4)]
        else:
            loc = self._locate_coarse(target_query, cur_obs, calibs)
            if not loc.ok or loc.xyz_world is None:
                return {
                    "ok": False,
                    "status": "locate_failed",
                    "arm": arm,
                    "target": target_query,
                    "reason": loc.note or "Failed to locate placement target in cam_head",
                }, cur_obs
            dx, dy, dz = loc.xyz_world
            dest_z_top = float(loc.z_top_w) if loc.z_top_w is not None else float(dz)
            dest_xyz_list = [round(float(v), 4) for v in loc.xyz_world]

        f7 = np.asarray(cur_obs["state"][f"{arm}_ee_pose"], dtype=np.float64).reshape(7)
        cur_gp = flange_pose7_to_grasp_pose(f7, geom=self.geom)
        use_yaw = float(yaw_deg) if yaw_deg is not None else float(cur_gp.yaw_deg)

        held_off = self._held_bottom_offset_m.get(arm, self.cfg.default_held_bottom_offset_m)
        z_place = max(
            self.geom.table_z_w + held_off,
            dest_z_top + self.cfg.min_table_clearance_m,
        ) + float(z_offset_m)
        z_pref = max(cur_gp.z, dest_z_top + held_off + self.cfg.transit_clearance_m, z_place + self.cfg.transit_clearance_m)
        z_min_transit = max(
            dest_z_top + held_off + self.cfg.min_transit_clearance_m,
            z_place + self.cfg.min_transit_clearance_m,
        )
        z_safe, use_yaw = self._find_reachable_clearance_pose(
            arm, dx, dy, z_pref, z_min_transit, use_yaw, cur_obs
        )
        z_place = min(z_safe - self.cfg.min_table_clearance_m, z_place)

        # 1. Level TCP transit at IK-verified clearance height (never tilts/flips held object!)
        kp_raise = KeyposeStep(
            left={"z": z_safe, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": use_yaw} if arm == "left" else None,
            right={"z": z_safe, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": use_yaw} if arm == "right" else None,
            mode="cartesian",
            speed="normal",
        )
        kp_transit = KeyposeStep(
            left={"x": dx, "y": dy, "z": z_safe, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": use_yaw} if arm == "left" else None,
            right={"x": dx, "y": dy, "z": z_safe, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": use_yaw} if arm == "right" else None,
            mode="joint",  # Executor automatically uses orientation-preserving cartesian while holding!
            speed="slow",
        )
        rep_t, cur_obs = self._run_kps([kp_raise, kp_transit], cur_obs, step_fn, is_done_fn)
        total_steps += rep_t.total_env_steps
        if rep_t.status != "reached":
            return {
                "ok": False,
                "status": rep_t.status,
                "stage": "transit",
                "arm": arm,
                "target": target_query,
                "dest_xyz_world": dest_xyz_list,
                "total_env_steps": total_steps,
                "reason": rep_t.reason,
            }, cur_obs

        # 2. Optional wrist-camera visual servo over placement target (auto-skips if occluded by held object)
        servo_info: dict[str, Any] = {"skipped": True}
        if use_wrist_servo and not (is_done_fn is not None and is_done_fn()):
            s_res, cur_obs = self.servo.center_over_target(
                arm=arm,
                target_query=target_query,
                z_plane_w=dest_z_top,
                obs=cur_obs,
                step_fn=step_fn,
                is_done_fn=is_done_fn,
                calibs_fn=get_calibs,
            )
            total_steps += s_res.total_env_steps
            servo_info = s_res.as_dict()

        # 3. Slow straight descent -> gentle release -> vertical retract
        desc_steps = [
            KeyposeStep(
                left={"z": z_place} if arm == "left" else None,
                right={"z": z_place} if arm == "right" else None,
                mode="cartesian",
                speed="slow",
            )
        ]
        rep_d, cur_obs = self._run_kps(desc_steps, cur_obs, step_fn, is_done_fn)
        total_steps += rep_d.total_env_steps
        # Note: if descent softly stalls on physical contact with surface/object, still release cleanly!
        if rep_d.status not in ("reached", "stalled"):
            return {
                "ok": False,
                "status": rep_d.status,
                "stage": "descend",
                "arm": arm,
                "target": target_query,
                "total_env_steps": total_steps,
                "reason": rep_d.reason,
            }, cur_obs

        if release:
            rel_steps = [
                KeyposeStep(
                    left_gripper=1.0 if arm == "left" else None,
                    right_gripper=1.0 if arm == "right" else None,
                    mode="cartesian",
                    speed="slow",
                    gripper_dwell_steps=6,
                ),
                KeyposeStep(
                    left={"z": z_safe} if arm == "left" else None,
                    right={"z": z_safe} if arm == "right" else None,
                    left_gripper=1.0 if arm == "left" else None,
                    right_gripper=1.0 if arm == "right" else None,
                    mode="cartesian",
                    speed="normal",
                ),
            ]
            rep_r, cur_obs = self._run_kps(rel_steps, cur_obs, step_fn, is_done_fn)
            total_steps += rep_r.total_env_steps
        else:
            rep_r = rep_d

        return {
            "ok": rep_r.status == "reached",
            "status": "placed" if rep_r.status == "reached" else rep_r.status,
            "arm": arm,
            "target": target_query,
            "dest_xyz_world": dest_xyz_list,
            "z_place": round(z_place, 4),
            "descent_status": rep_d.status,
            "wrist_servo": servo_info,
            "gripper_contact": rep_r.gripper_contact,
            "total_env_steps": total_steps,
            "reason": rep_r.reason,
        }, cur_obs

    def push_or_slide(
        self,
        arm: str,
        target_query: str,
        delta_xyz: list[float],
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        closed_gripper: bool = True,
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """General contact-rich linear push / slide / press primitive."""
        if arm not in ("left", "right"):
            return {"ok": False, "status": "invalid_arm", "reason": f"Invalid arm: {arm!r}"}, obs
        if len(delta_xyz) != 3:
            return {"ok": False, "status": "invalid_delta", "reason": "delta_xyz must have 3 elements [dx, dy, dz]"}, obs

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        cur_obs = obs
        calibs = get_calibs(cur_obs)
        loc = self._locate_coarse(target_query, cur_obs, calibs)
        if not loc.ok or loc.xyz_world is None:
            return {"ok": False, "status": "locate_failed", "arm": arm, "target": target_query, "reason": loc.note}, cur_obs

        x0, y0, z0 = loc.xyz_world
        z_top = float(loc.z_top_w) if loc.z_top_w is not None else float(z0)
        dx, dy, dz = (float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2]))
        horiz_dist = float(np.hypot(dx, dy))

        if horiz_dist >= 0.005:
            # Horizontal push/slide: project SAM footprint onto push direction to stage behind rear edge
            obj_pts_xy: np.ndarray | None = None
            ext = getattr(loc, "extremes_xy_w", None)
            bbox = getattr(loc, "bbox_xy_w", None)
            pts_list: list[list[float]] = []
            if isinstance(ext, dict):
                for v in ext.values():
                    if isinstance(v, (list, tuple)) and len(v) == 2:
                        pts_list.append([float(v[0]), float(v[1])])
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                bx0, by0, bx1, by1 = [float(v) for v in bbox]
                pts_list.extend([[bx0, by0], [bx0, by1], [bx1, by0], [bx1, by1]])
            if len(pts_list) >= 4:
                obj_pts_xy = np.asarray(pts_list, dtype=np.float64)

            (sx, sy), (ex, ey) = compute_push_staging_xy(
                obj_xy=obj_pts_xy,
                centroid_xy=(x0, y0),
                delta_xy=(dx, dy),
                finger_half_width_m=self.cfg.push_finger_half_width_m,
                approach_margin_m=self.cfg.push_approach_margin_m,
            )
            z_contact = max(
                self.geom.table_z_w + self.cfg.min_table_clearance_m,
                0.5 * (self.geom.table_z_w + z_top),
            )
        else:
            # Vertical press / tap directly above target center
            sx, sy = x0, y0
            ex, ey = x0 + dx, y0 + dy
            z_contact = max(self.geom.table_z_w + self.cfg.min_table_clearance_m, float(z0))

        z_hover, _ = self._find_reachable_clearance_pose(
            arm, sx, sy, z_top + self.cfg.hover_clearance_m, z_top + self.cfg.min_hover_clearance_m, 0.0, cur_obs
        )
        g_cmd = 0.0 if closed_gripper else 1.0

        steps = [
            KeyposeStep(
                left={"x": sx, "y": sy, "z": z_hover, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0} if arm == "left" else None,
                right={"x": sx, "y": sy, "z": z_hover, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0} if arm == "right" else None,
                left_gripper=g_cmd if arm == "left" else None,
                right_gripper=g_cmd if arm == "right" else None,
                mode="joint",
                speed="normal",
                gripper_dwell_steps=3,
            ),
            KeyposeStep(
                left={"z": z_contact} if arm == "left" else None,
                right={"z": z_contact} if arm == "right" else None,
                mode="cartesian",
                speed="slow",
            ),
            KeyposeStep(
                left={"x": ex, "y": ey, "z": max(self.geom.table_z_w + self.cfg.top_rim_inset_m, z_contact + dz)} if arm == "left" else None,
                right={"x": ex, "y": ey, "z": max(self.geom.table_z_w + self.cfg.top_rim_inset_m, z_contact + dz)} if arm == "right" else None,
                mode="cartesian",
                speed="slow",
            ),
            KeyposeStep(
                left={"z": z_hover} if arm == "left" else None,
                right={"z": z_hover} if arm == "right" else None,
                mode="cartesian",
                speed="normal",
            ),
        ]
        rep, cur_obs = self._run_kps(steps, cur_obs, step_fn, is_done_fn)
        return {
            "ok": rep.status == "reached",
            "status": rep.status,
            "arm": arm,
            "target": target_query,
            "start_xy": [round(sx, 4), round(sy, 4)],
            "end_xy": [round(ex, 4), round(ey, 4)],
            "delta_xyz": [round(dx, 4), round(dy, 4), round(dz, 4)],
            "total_env_steps": rep.total_env_steps,
            "reason": rep.reason,
        }, cur_obs

    def rotate_in_plane(
        self,
        arm: str,
        target_query: str,
        dtheta_deg: float,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        lift_m: float = 0.0,
        approx_xyz: list[float] | None = None,
        use_wrist_servo: bool = True,
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """General in-plane rotation primitive: grasps target, rotates by `dtheta_deg` (CCW about +Z)
        while keeping it on the table (`lift_m=0.0`) or slightly lifted (`lift_m>0`), automatically
        chunking large rotations (>75 deg) into wrist-safe relay turns."""
        if arm not in ("left", "right"):
            return {"ok": False, "status": "invalid_arm", "reason": f"Invalid arm: {arm!r}"}, obs

        # Wrap dtheta_deg to (-180, 180]
        rem = ((float(dtheta_deg) + 180.0) % 360.0) - 180.0
        if abs(rem) < 1.0:
            return {"ok": True, "status": "reached", "arm": arm, "dtheta_deg": 0.0, "total_env_steps": 0, "reason": "ok"}, obs

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        cur_obs = obs
        calibs = get_calibs(cur_obs)
        total_steps = 0

        loc = None
        if approx_xyz is not None and len(approx_xyz) == 3:
            x0, y0, z0 = (float(approx_xyz[0]), float(approx_xyz[1]), float(approx_xyz[2]))
            z_top = z0 + self.cfg.top_rim_inset_m
            base_yaw = 0.0
        else:
            loc = self._locate_coarse(target_query, cur_obs, calibs)
            if not loc.ok or loc.xyz_world is None:
                return {"ok": False, "status": "locate_failed", "arm": arm, "target": target_query, "reason": loc.note}, cur_obs
            x0, y0, z0 = loc.xyz_world
            z_top = float(loc.z_top_w) if loc.z_top_w is not None else float(z0)
            base_yaw = float(loc.recommended_grasp_yaw_deg or 0.0)

        z_grasp = max(self.geom.table_z_w + self.cfg.min_table_clearance_m, min(z_top, float(z0)))
        z_rot = z_grasp + max(0.0, float(lift_m))
        z_hover, base_yaw = self._find_reachable_clearance_pose(
            arm, x0, y0, z_top + self.cfg.hover_clearance_m, z_top + self.cfg.min_hover_clearance_m, base_yaw, cur_obs
        )

        # Split large rotations into <= 75 deg wrist-safe relay chunks
        max_chunk = 75.0
        n_chunks = max(1, int(np.ceil(abs(rem) / max_chunk)))
        chunk_deg = rem / float(n_chunks)
        rotated_deg = 0.0

        for c_idx in range(n_chunks):
            if is_done_fn is not None and is_done_fn():
                break
            # Choose starting yaw centered so [start_yaw, start_yaw + chunk_deg] stays inside [-90, 90]
            start_yaw = base_yaw if abs(base_yaw + chunk_deg) <= 88.0 else float(np.clip(-0.5 * chunk_deg, -60.0, 60.0))
            end_yaw = start_yaw + chunk_deg

            kp_hover = KeyposeStep(
                left={"x": x0, "y": y0, "z": z_hover, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": start_yaw} if arm == "left" else None,
                right={"x": x0, "y": y0, "z": z_hover, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": start_yaw} if arm == "right" else None,
                left_gripper=1.0 if arm == "left" else None,
                right_gripper=1.0 if arm == "right" else None,
                mode="joint",
                speed="normal",
                gripper_dwell_steps=3,
            )
            rep_h, cur_obs = self._run_kps([kp_hover], cur_obs, step_fn, is_done_fn)
            total_steps += rep_h.total_env_steps
            if rep_h.status != "reached":
                return {
                    "ok": False, "status": rep_h.status, "arm": arm, "target": target_query,
                    "rotated_deg": round(rotated_deg, 1), "total_env_steps": total_steps, "reason": rep_h.reason,
                }, cur_obs

            if c_idx == 0 and use_wrist_servo and not (is_done_fn is not None and is_done_fn()):
                s_res, cur_obs = self.servo.center_over_target(
                    arm=arm, target_query=target_query, z_plane_w=z_grasp,
                    obs=cur_obs, step_fn=step_fn, is_done_fn=is_done_fn, calibs_fn=get_calibs,
                )
                total_steps += s_res.total_env_steps
                if s_res.ok:
                    x0, y0 = s_res.centered_xy_w

            turn_steps: list[KeyposeStep] = [
                KeyposeStep(
                    left={"z": z_grasp} if arm == "left" else None,
                    right={"z": z_grasp} if arm == "right" else None,
                    mode="cartesian", speed="slow",
                ),
                KeyposeStep(
                    left_gripper=0.0 if arm == "left" else None,
                    right_gripper=0.0 if arm == "right" else None,
                    mode="cartesian", speed="slow", gripper_dwell_steps=6,
                ),
            ]
            if lift_m > 0.002:
                turn_steps.append(KeyposeStep(
                    left={"z": z_rot} if arm == "left" else None,
                    right={"z": z_rot} if arm == "right" else None,
                    left_gripper=0.0 if arm == "left" else None,
                    right_gripper=0.0 if arm == "right" else None,
                    mode="cartesian", speed="slow",
                ))
            turn_steps.append(KeyposeStep(
                left={"yaw_deg": end_yaw} if arm == "left" else None,
                right={"yaw_deg": end_yaw} if arm == "right" else None,
                left_gripper=0.0 if arm == "left" else None,
                right_gripper=0.0 if arm == "right" else None,
                mode="cartesian", speed="slow",
            ))
            if lift_m > 0.002:
                turn_steps.append(KeyposeStep(
                    left={"z": z_grasp} if arm == "left" else None,
                    right={"z": z_grasp} if arm == "right" else None,
                    left_gripper=0.0 if arm == "left" else None,
                    right_gripper=0.0 if arm == "right" else None,
                    mode="cartesian", speed="slow",
                ))
            turn_steps.extend([
                KeyposeStep(
                    left_gripper=1.0 if arm == "left" else None,
                    right_gripper=1.0 if arm == "right" else None,
                    mode="cartesian", speed="slow", gripper_dwell_steps=5,
                ),
                KeyposeStep(
                    left={"z": z_hover} if arm == "left" else None,
                    right={"z": z_hover} if arm == "right" else None,
                    left_gripper=1.0 if arm == "left" else None,
                    right_gripper=1.0 if arm == "right" else None,
                    mode="cartesian", speed="normal",
                ),
            ])
            rep_t, cur_obs = self._run_kps(turn_steps, cur_obs, step_fn, is_done_fn)
            total_steps += rep_t.total_env_steps
            if rep_t.status != "reached":
                return {
                    "ok": False, "status": rep_t.status, "arm": arm, "target": target_query,
                    "rotated_deg": round(rotated_deg, 1), "total_env_steps": total_steps, "reason": rep_t.reason,
                }, cur_obs
            rotated_deg += chunk_deg

        return {
            "ok": True,
            "status": "rotated",
            "arm": arm,
            "target": target_query,
            "dtheta_deg": round(rem, 1),
            "rotated_deg": round(rotated_deg, 1),
            "chunks": n_chunks,
            "total_env_steps": total_steps,
            "reason": "ok",
        }, cur_obs

    def active_measure(
        self,
        arm: str,
        target_query: str,
        obs: Mapping[str, Any],
        step_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
        is_done_fn: Callable[[], bool] | None = None,
        calibs_fn: Callable[[Mapping[str, Any]], Mapping[str, CameraCalibration]] | None = None,
        approx_xyz: list[float] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """Active multi-view RGB ray triangulation (head + close-range FK wrist camera).

        Moves `arm`'s wrist camera to a clear vantage point above `target_query`, extracts
        calibrated rays from `cam_head` and `cam_{arm}_wrist` (with optional SAM2 centroid
        refinement), and solves closed-form N-view least-squares 3D intersection.
        """
        if arm not in ("left", "right"):
            msg = f"Invalid arm: {arm!r}"
            return {"ok": False, "status": "invalid_arm", "error": msg, "reason": msg}, obs

        get_calibs = calibs_fn or (lambda o: build_arx_x5_calibrations(o))  # type: ignore[arg-type]
        cur_obs = obs
        calibs = get_calibs(cur_obs)
        total_steps = 0
        rays: list[tuple[np.ndarray, np.ndarray]] = []

        # 1. Head-camera ray & coarse vantage point
        loc = self._locate_coarse(target_query, cur_obs, calibs)
        loc_d = loc.as_dict() if loc is not None else {}
        head_calib = calibs.get("cam_head")
        if loc.ok and getattr(loc, "point_norm_yx", None) is not None and head_calib is not None:
            u_h, v_h = norm_yx_to_pixel_uv(loc.point_norm_yx, head_calib.width, head_calib.height)
            rays.append(pixel_to_world_ray(u_h, v_h, head_calib))

        if approx_xyz is not None and len(approx_xyz) == 3:
            x0, y0, z0 = (float(approx_xyz[0]), float(approx_xyz[1]), float(approx_xyz[2]))
        elif loc.ok and loc.xyz_world is not None:
            x0, y0, z0 = loc.xyz_world
        else:
            msg = loc.note or "Failed to obtain coarse vantage point"
            return {
                "ok": False,
                "status": "locate_failed",
                "arm": arm,
                "target": target_query,
                "error": msg,
                "reason": msg,
            }, cur_obs

        z_top = float(loc.z_top_w) if (loc.ok and loc.z_top_w is not None) else z0
        z_vantage, _ = self._find_reachable_clearance_pose(
            arm,
            x0,
            y0,
            z_top + self.cfg.hover_clearance_m,
            z_top + self.cfg.min_hover_clearance_m,
            0.0,
            cur_obs,
        )

        # 2. Move wrist camera to vantage point
        kp_v = KeyposeStep(
            left={"x": x0, "y": y0, "z": z_vantage, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0} if arm == "left" else None,
            right={"x": x0, "y": y0, "z": z_vantage, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0} if arm == "right" else None,
            mode="joint",
            speed="normal",
        )
        rep, cur_obs = self._run_kps([kp_v], cur_obs, step_fn, is_done_fn)
        total_steps += rep.total_env_steps
        if rep.status != "reached":
            return {
                "ok": False,
                "status": rep.status,
                "arm": arm,
                "target": target_query,
                "total_env_steps": total_steps,
                "error": rep.reason,
                "reason": rep.reason,
            }, cur_obs

        # 3. Close-range wrist observation -> 2nd calibrated ray
        cam_name = f"cam_{arm}_wrist"
        calibs_w = get_calibs(cur_obs)
        wrist_img = cur_obs.get("vision", {}).get(cam_name, {}).get("color")
        wrist_calib = calibs_w.get(cam_name)
        if wrist_img is not None and wrist_calib is not None and self.vision.vlm_point_fn is not None:
            H, W = wrist_img.shape[:2]
            vis = annotate_grid_rgb(wrist_img)
            prompt = (
                f"In this close-up wrist camera view, locate the center of '{target_query}'. "
                'Return ONLY compact JSON: {"point": [y, x]} with integers in [0, 1000]. '
                'If the target is not visible, return {"point": [-1, -1]}.'
            )
            pt = parse_norm_point_json(self.vision.vlm_point_fn(vis, prompt))
            if pt is not None:
                u_p, v_p = norm_yx_to_pixel_uv(pt, W, H)
                uv_w = (u_p, v_p)
                if self.vision.segment_fn is not None:
                    mask = self.vision.segment_fn(wrist_img, u_p, v_p)
                    if mask is not None and mask.shape == (H, W) and int(np.count_nonzero(mask)) >= 20:
                        ys, xs = np.nonzero(mask)
                        uv_w = (float(np.median(xs)), float(np.median(ys)))
                rays.append(pixel_to_world_ray(uv_w[0], uv_w[1], wrist_calib))

        # Preserve consistent coarse geometric footprint fields so measure(q) and measure(q, arm=...) share one schema
        geom_fields: dict[str, Any] = {
            "z_top_w": round(float(z_top), 4),
            "bbox_xy_w": loc_d.get("bbox_xy_w"),
            "extremes_xy_w": loc_d.get("extremes_xy_w"),
            "recommended_grasp_yaw_deg": loc_d.get("recommended_grasp_yaw_deg"),
            "minor_width_m": loc_d.get("minor_width_m"),
        }

        tri = triangulate_rays_world(rays, min_parallax_deg=5.0, max_residual_m=0.03)
        if tri.ok and tri.xyz_world is not None:
            tri_xyz = [round(float(v), 4) for v in tri.xyz_world]
            geom_fields["z_top_w"] = round(max(float(tri.xyz_world[2]), float(z_top)), 4)
            return {
                "ok": True,
                "status": "triangulated",
                "arm": arm,
                "target": target_query,
                "xyz_world": tri_xyz,
                **geom_fields,
                "rms_residual_m": round(float(tri.rms_residual_m), 5),
                "max_parallax_deg": round(float(tri.max_parallax_deg), 2),
                "num_views": tri.num_views,
                "coarse_xyz_world": [round(float(v), 4) for v in (x0, y0, z0)],
                "total_env_steps": total_steps,
                "reason": "ok",
            }, cur_obs

        fallback_ok = bool(loc.ok) or (approx_xyz is not None and len(approx_xyz) == 3)
        out_fb: dict[str, Any] = {
            "ok": fallback_ok,
            "status": "coarse_fallback",
            "arm": arm,
            "target": target_query,
            "xyz_world": [round(float(v), 4) for v in (x0, y0, z0)],
            **geom_fields,
            "triangulation_note": tri.note,
            "total_env_steps": total_steps,
            "reason": f"triangulation fallback ({tri.note})",
        }
        if not fallback_ok:
            out_fb["error"] = out_fb["reason"]
        return out_fb, cur_obs
