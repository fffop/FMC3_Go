"""Unit tests for core/visual_servo.py and core/skill_primitives.py (Eye-in-Hand IBVS & skills)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.motion_executor import KeyposeMotionExecutor
from core.pose_math import flange_pose7_to_grasp_pose
from core.skill_primitives import ManipulationSkills
from core.vision_tools import VisionToolkit, build_arx_x5_calibrations, project_world_to_pixel
from core.visual_servo import EyeInHandVisualServo
from tests.test_motion_executor import MockPlanner, MockSim


def test_eye_in_hand_visual_servo_eliminates_25mm_coarse_error() -> None:
    """Wrist-camera IBVS converges from a 25mm coarse hover error to < 3mm XY error."""
    sim = MockSim()
    ex = KeyposeMotionExecutor(MockPlanner())
    true_obj_w = np.array([-0.180, -0.220, 0.810], dtype=np.float64)

    # Move left arm to a deliberately 25mm off-center coarse hover pose
    from core.motion_executor import KeyposeStep
    ex.execute_keyposes(
        [KeyposeStep(left={"x": -0.155, "y": -0.200, "z": 0.930, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}, mode="joint")],
        sim.obs(),
        sim.step,
    )

    H, W = 240, 320
    cur_obs_box = [None]

    def _obs_with_wrist() -> dict[str, Any]:
        o = sim.obs()
        o["vision"] = {
            "cam_head": {"color": np.zeros((H, W, 3), dtype=np.uint8)},
            "cam_left_wrist": {"color": np.zeros((H, W, 3), dtype=np.uint8)},
        }
        cur_obs_box[0] = o
        return o

    def _step(act: dict[str, Any]) -> Mapping[str, Any]:
        sim.step(act)
        return _obs_with_wrist()

    # Oracle wrist projection simulating exact close-range appearance of true_obj_w
    def _vlm_point(img: np.ndarray, prompt: str) -> str:
        calibs = build_arx_x5_calibrations(cur_obs_box[0])
        uv = project_world_to_pixel(true_obj_w, calibs["cam_left_wrist"])
        assert uv is not None
        x_n = int(round(uv[0] / (W - 1) * 1000))
        y_n = int(round(uv[1] / (H - 1) * 1000))
        return json.dumps({"point": [y_n, x_n]})

    def _sam_mask(img: np.ndarray, u: float, v: float) -> np.ndarray:
        calibs = build_arx_x5_calibrations(cur_obs_box[0])
        uv = project_world_to_pixel(true_obj_w, calibs["cam_left_wrist"])
        assert uv is not None
        m = np.zeros((H, W), dtype=bool)
        ui, vi = int(round(uv[0])), int(round(uv[1]))
        m[max(0, vi - 8) : min(H, vi + 9), max(0, ui - 8) : min(W, ui + 9)] = True
        return m

    vt = VisionToolkit(vlm_point_fn=_vlm_point, segment_fn=_sam_mask)
    servo = EyeInHandVisualServo(ex, vt, tol_m=0.003, max_iters=3)
    res, obs_after = servo.center_over_target("left", "target cup", z_plane_w=0.810, obs=_obs_with_wrist(), step_fn=_step)

    assert res.ok and res.converged, res
    assert res.final_err_m < 0.003, res
    gp = flange_pose7_to_grasp_pose(np.asarray(obs_after["state"]["left_ee_pose"]))
    assert math.hypot(gp.x - true_obj_w[0], gp.y - true_obj_w[1]) < 0.003, (gp, true_obj_w)


def test_closed_loop_pick_place_and_push_skills() -> None:
    """ManipulationSkills runs pick_object (with holding check), place_object, and push_or_slide."""

    class HoldingSim(MockSim):
        def step(self, action: dict[str, Any]) -> Mapping[str, Any]:
            super().step(action)
            # Simulate holding a 4cm object when left gripper commands close
            if float(action["left_ee_joint_state"][0]) <= 0.15:
                self.g["left"] = 0.50
            return self.obs()

    sim = HoldingSim()
    ex = KeyposeMotionExecutor(MockPlanner())
    H, W = 240, 320

    def _attach_vis(o: dict[str, Any]) -> dict[str, Any]:
        o["vision"] = {
            "cam_head": {"color": np.zeros((H, W, 3), dtype=np.uint8)},
            "cam_left_wrist": {"color": np.zeros((H, W, 3), dtype=np.uint8)},
        }
        return o

    def _step(act: dict[str, Any]) -> Mapping[str, Any]:
        return _attach_vis(dict(sim.step(act)))

    # Head camera points near center tabletop; wrist servo skipped in pure-black mock
    vt = VisionToolkit(vlm_point_fn=lambda im, pr: '{"point": [550, 420]}')
    servo = EyeInHandVisualServo(ex, vt)
    skills = ManipulationSkills(ex, vt, servo)

    obs0 = _attach_vis(dict(sim.obs()))
    r_pick, obs1 = skills.pick_object("left", "yellow cup", obs0, _step, use_wrist_servo=False)
    assert r_pick["ok"] and r_pick["status"] == "picked", r_pick
    assert r_pick["gripper_contact"]["left"] == "holding"

    r_place, obs2 = skills.place_object("left", "red block", obs1, _step, use_wrist_servo=False)
    assert r_place["ok"] and r_place["status"] == "placed", r_place
    assert r_place["gripper_contact"]["left"] == "open"

    r_push, _ = skills.push_or_slide("left", "red block", [0.04, 0.0, 0.0], obs2, _step)
    assert r_push["ok"] and r_push["status"] == "reached", r_push


if __name__ == "__main__":
    test_eye_in_hand_visual_servo_eliminates_25mm_coarse_error()
    test_closed_loop_pick_place_and_push_skills()
    print("[PASS] test_visual_servo_and_skills: all 2 test groups passed!")
