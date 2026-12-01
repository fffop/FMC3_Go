"""Unit Tests for Multi-View Ray Triangulation & Sandboxed Python Cell Runtime."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory
from core.motion_executor import KeyposeMotionExecutor
from core.pose_math import DEFAULT_GEOMETRY, GraspPose, grasp_pose_to_flange_pose7
from core.python_sandbox import PythonCellSandbox
from core.skill_primitives import ManipulationSkills
from core.triangulation import triangulate_pixels_world, triangulate_rays_world
from core.vision_tools import (
    VisionToolkit,
    build_arx_x5_calibrations,
    project_world_to_pixel,
)
from core.visual_servo import EyeInHandVisualServo


class _MockPlanner:
    def solve_ik(self, arm: str, q_init: np.ndarray, target_flange_pose7: np.ndarray) -> np.ndarray | None:
        return np.asarray(target_flange_pose7[:6], dtype=np.float64)

    def plan_joint_path(self, arm: str, q_start: np.ndarray, q_goal: np.ndarray) -> np.ndarray:
        return np.linspace(q_start, q_goal, 4)


def _make_mock_obs(left_gp: GraspPose, right_gp: GraspPose, lg: float = 1.0, rg: float = 1.0) -> dict:
    lf7 = grasp_pose_to_flange_pose7(left_gp)
    rf7 = grasp_pose_to_flange_pose7(right_gp)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    return {
        "state": {
            "left_arm_joint_state": lf7[:6].copy(),
            "right_arm_joint_state": rf7[:6].copy(),
            "left_ee_pose": lf7,
            "right_ee_pose": rf7,
            "left_ee_joint_state": np.array([lg], dtype=np.float64),
            "right_ee_joint_state": np.array([rg], dtype=np.float64),
        },
        "vision": {
            "cam_head": {"color": img.copy()},
            "cam_left_wrist": {"color": img.copy()},
            "cam_right_wrist": {"color": img.copy()},
        },
    }


def test_triangulation_exact_and_noisy() -> None:
    # Build realistic calibrated head + left_wrist cameras via ARX X5 FK
    left_gp = GraspPose(x=-0.12, y=-0.02, z=0.96, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    right_gp = GraspPose(x=0.18, y=-0.05, z=0.96, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    obs = _make_mock_obs(left_gp, right_gp)
    calibs = build_arx_x5_calibrations(obs)

    gt_pt = np.array([-0.10, 0.02, 0.83], dtype=np.float64)
    uv_head = project_world_to_pixel(gt_pt, calibs["cam_head"])
    uv_wrist = project_world_to_pixel(gt_pt, calibs["cam_left_wrist"])
    assert uv_head is not None and uv_wrist is not None

    res = triangulate_pixels_world(
        [(calibs["cam_head"], uv_head[0], uv_head[1]), (calibs["cam_left_wrist"], uv_wrist[0], uv_wrist[1])]
    )
    assert res.ok and res.xyz_world is not None
    err = float(np.linalg.norm(np.array(res.xyz_world) - gt_pt))
    assert err < 1e-6, f"Expected exact triangulation, got err={err}"
    assert res.rms_residual_m < 1e-6
    assert res.max_parallax_deg > 10.0

    # Noisy 1.5px observation should stay within a few millimeters
    res_noisy = triangulate_pixels_world(
        [
            (calibs["cam_head"], uv_head[0] + 1.5, uv_head[1] - 1.0),
            (calibs["cam_left_wrist"], uv_wrist[0] - 1.0, uv_wrist[1] + 1.5),
        ]
    )
    assert res_noisy.ok and res_noisy.xyz_world is not None
    err_noisy = float(np.linalg.norm(np.array(res_noisy.xyz_world) - gt_pt))
    assert err_noisy < 0.008, f"Expected < 8mm noisy error, got {err_noisy*1000:.2f}mm"

    # Parallel rays must be rejected
    o1 = np.array([0.0, 0.0, 1.0])
    o2 = np.array([0.1, 0.0, 1.0])
    d_par = np.array([0.0, 0.0, -1.0])
    res_par = triangulate_rays_world([(o1, d_par), (o2, d_par)])
    assert not res_par.ok

    # Huge skew residual must be rejected
    res_skew = triangulate_rays_world(
        [(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])), (np.array([0.0, 0.2, 0.8]), np.array([1.0, 0.0, 0.0]))],
        max_residual_m=0.02,
    )
    assert not res_skew.ok
    print("[PASS] test_triangulation_exact_and_noisy")


def test_python_sandbox_security_and_persistence() -> None:
    left_gp = GraspPose(x=-0.15, y=-0.05, z=0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    right_gp = GraspPose(x=0.15, y=-0.05, z=0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    obs = _make_mock_obs(left_gp, right_gp)

    planner = _MockPlanner()
    executor = KeyposeMotionExecutor(planner)  # type: ignore[arg-type]
    vision = VisionToolkit(vlm_point_fn=lambda img, prompt: '{"point": [500, 500]}')
    servo = EyeInHandVisualServo(executor, vision)
    skills = ManipulationSkills(executor, vision, servo)
    mem = EpisodeMemory()
    sandbox = PythonCellSandbox()

    def _step(a: dict) -> dict:
        return obs

    # 1. Security: disallowed imports, dunder access, forbidden builtins
    for bad_code in [
        "import os\nprint(os.listdir('.'))",
        "from subprocess import run",
        "x = ().__class__.__base__",
        "open('/etc/passwd')",
        "eval('1+1')",
    ]:
        r = sandbox.execute_cell(bad_code, executor, vision, skills, mem, obs, _step, lambda: False)
        assert not r.ok and r.error is not None, f"Expected sandbox to block: {bad_code}"

    # 2. Valid math + state + memory persistence across cells
    r1 = sandbox.execute_cell(
        "import math\nst = robot.state()\nmemory['saved_x'] = st['left']['x']\nval = round(math.hypot(3, 4), 2)\nprint('v=', val)",
        executor, vision, skills, mem, obs, _step, lambda: False,
    )
    assert r1.ok, f"Cell 1 failed: {r1.error}"
    assert "v= 5.0" in r1.stdout
    assert not r1.had_motion
    assert mem.get("saved_x")["value"] == -0.15

    # 3. Persistence in Cell 2 + triangulation + snapshot
    r2 = sandbox.execute_cell(
        "snap = robot.snapshot('cam_head', 'check')\n"
        "r_a = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])\n"
        "r_b = ([0.2, 0.0, 1.0], [-0.2, 0.0, -0.2])\n"
        "tri = robot.triangulate([r_a, r_b])\n"
        "print(val, memory['saved_x'], tri['ok'], round(tri['xyz_world'][2], 3))",
        executor, vision, skills, mem, obs, _step, lambda: False,
    )
    assert r2.ok, f"Cell 2 failed: {r2.error}"
    assert "5.0 -0.15 True 0.8" in r2.stdout
    assert len(r2.snapshots) == 1

    # 4. HexaShell 14 atomic tools smoke check (dry_run goto, things, image, camera, to_world, to_pixel, find, wait, home)
    sandbox.set_initial_obs(obs, instruction="Test instruction")
    r_hex = sandbox.execute_cell(
        "assert robot.task() == 'Test instruction'\n"
        "dr = robot.goto('left', x=-0.15, y=-0.05, z=0.90, pitch_deg=0, roll_deg=0, yaw_deg=0, dry_run=True)\n"
        "assert dr['ok'] and dr['reachable']\n"
        "robot.things('anchor', [0.1, 0.2, 0.77])\n"
        "assert robot.things('anchor') == [0.1, 0.2, 0.77]\n"
        "img = robot.image('cam_head')\n"
        "assert img is not None and img.shape == (480, 640, 3)\n"
        "cam = robot.camera('cam_head')\n"
        "assert cam['K'].shape == (3, 3)\n"
        "tw = robot.to_world('cam_head', 320, 240)\n"
        "assert tw['plane_xyz'] is not None\n"
        "uv = robot.to_pixel('cam_head', tw['plane_xyz'])\n"
        "assert uv is not None and abs(uv[0] - 320) < 1.5\n"
        "f = robot.find('obj', 'cam_head')\n"
        "assert f['ok']\n"
        "w = robot.wait(2)\n"
        "assert w['ok'] and w['total_env_steps'] == 2\n"
        "h = robot.home('both')\n"
        "assert h['ok'] and h['status'] == 'returned_home'\n"
        "print('HEXASHELL_14_OK')\n",
        executor, vision, skills, mem, obs, _step, lambda: False,
    )
    assert r_hex.ok, f"HexaShell 14 check failed: {r_hex.error}"
    assert "HEXASHELL_14_OK" in r_hex.stdout

    # 5. Episode reset wipes variables completely
    sandbox.reset()
    mem.reset()
    r3 = sandbox.execute_cell("print(val)", executor, vision, skills, mem, obs, _step, lambda: False)
    assert not r3.ok and "NameError" in (r3.error or "")
    print("[PASS] test_python_sandbox_security_and_persistence")


if __name__ == "__main__":
    test_triangulation_exact_and_noisy()
    test_python_sandbox_security_and_persistence()
