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

    def plan_joint_path(self, arm: str, q_start: np.ndarray, target_flange7: np.ndarray) -> np.ndarray:
        q0 = np.asarray(q_start, dtype=np.float64).reshape(-1)
        q1 = np.asarray(target_flange7, dtype=np.float64).reshape(-1)[: q0.size]
        return np.linspace(q0, q1, 4)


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


class _FailingIKPlanner(_MockPlanner):
    def solve_ik(self, arm: str, q_init: np.ndarray, target_flange_pose7: np.ndarray) -> np.ndarray | None:
        return None

    def plan_joint_path(self, arm: str, q_start: np.ndarray, q_goal: np.ndarray) -> np.ndarray | None:
        return None


def test_sdk_contract_and_fail_fast() -> None:
    """Automated SDK contract test: verifies prompt-to-code parity, fail-fast goto,
    unified measure schema, memory/memory.kv/things sync, and input validation."""
    import inspect
    import re
    from core.agent_loop import FROZEN_SYSTEM_PROMPT
    from core.python_sandbox import RobotCellProxy

    # 1. Every `robot.<method>(` referenced in FROZEN_SYSTEM_PROMPT must exist on RobotCellProxy
    referenced = set(re.findall(r"robot\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", FROZEN_SYSTEM_PROMPT))
    assert len(referenced) >= 14, f"Expected >= 14 documented robot methods, got {referenced}"
    for name in sorted(referenced):
        assert hasattr(RobotCellProxy, name), f"Prompt documents robot.{name}() but RobotCellProxy lacks it"
        assert callable(getattr(RobotCellProxy, name))

    # Verify goto signature includes check and dry_run defaults
    goto_sig = inspect.signature(RobotCellProxy.goto)
    assert goto_sig.parameters["dry_run"].default is False
    assert goto_sig.parameters["check"].default is True

    left_gp = GraspPose(x=-0.15, y=-0.05, z=0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    right_gp = GraspPose(x=0.15, y=-0.05, z=0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    obs = _make_mock_obs(left_gp, right_gp)

    # 2. Fail-fast goto prevents subsequent gripper(1.0) midair drop
    fail_executor = KeyposeMotionExecutor(_FailingIKPlanner())  # type: ignore[arg-type]
    vision = VisionToolkit(vlm_point_fn=lambda img, prompt: '{"point": [500, 500]}')
    servo = EyeInHandVisualServo(fail_executor, vision)
    skills = ManipulationSkills(fail_executor, vision, servo)
    mem = EpisodeMemory()
    sandbox = PythonCellSandbox()
    sandbox.set_initial_obs(obs, instruction="Contract test")

    r_fail = sandbox.execute_cell(
        "dropped = False\n"
        "robot.goto('left', x=0.05, y=0.0, z=0.90, pitch_deg=0, roll_deg=0, yaw_deg=0)\n"
        "dropped = True\n",
        fail_executor, vision, skills, mem, obs, lambda a: obs, lambda: False,
    )
    assert not r_fail.ok and "RuntimeError" in (r_fail.error or ""), f"Expected fail-fast RuntimeError, got: {r_fail.error}"
    assert sandbox._ns.get("dropped") is False, "Subsequent line must NOT run after failed goto!"

    # check=False and dry_run=True do NOT raise and include ok=False
    r_nocheck = sandbox.execute_cell(
        "res = robot.goto('left', x=0.05, y=0.0, z=0.90, pitch_deg=0, roll_deg=0, yaw_deg=0, check=False)\n"
        "assert res['ok'] is False and res['status'] == 'ik_failed'\n"
        "dr = robot.goto('left', x=0.05, y=0.0, z=0.90, pitch_deg=0, roll_deg=0, yaw_deg=0, dry_run=True)\n"
        "assert dr['ok'] is False and dr['reachable'] is False and dr['status'] == 'ik_failed'\n",
        fail_executor, vision, skills, mem, obs, lambda a: obs, lambda: False,
    )
    assert r_nocheck.ok, f"check=False / dry_run=True failed: {r_nocheck.error}"

    # 3. Full schema check on working planner: state, measure(None vs arm), memory/memory.kv/things,
    #    triangulate(to_world dicts), gripper, find/look error fields, input validation
    ok_executor = KeyposeMotionExecutor(_MockPlanner())  # type: ignore[arg-type]
    ok_servo = EyeInHandVisualServo(ok_executor, vision)
    ok_skills = ManipulationSkills(ok_executor, vision, ok_servo)
    sandbox.reset()
    mem.reset()
    sandbox.set_initial_obs(obs, instruction="Contract test 2")

    r_schema = sandbox.execute_cell(
        "st = robot.state()\n"
        "for k in ('done', 'table_z_w', 'workspace_x_bounds', 'workspace_y_bounds', 'workspace_z_bounds', 'left', 'right'):\n"
        "    assert k in st, f'missing state key {k}'\n"
        "for k in ('x', 'y', 'z', 'pitch_deg', 'roll_deg', 'yaw_deg', 'gripper', 'holding', 'robot_xyz'):\n"
        "    assert k in st['left'], f'missing arm state key {k}'\n"
        # memory / memory.kv / robot.things parity
        "memory['a'] = 1\n"
        "memory.kv['b'] = 2\n"
        "robot.things('c', 3)\n"
        "assert memory['b'] == 2 and memory.kv['c'] == 3 and robot.things('a') == 1\n"
        # measure(None) and measure(arm='left') share identical core geometry keys
        "m1 = robot.measure('obj')\n"
        "m2 = robot.measure('obj', arm='left', approx_xyz=np.array([-0.15, -0.05, 0.80]))\n"
        "core_keys = ('ok', 'xyz_world', 'z_top_w', 'bbox_xy_w', 'extremes_xy_w', 'recommended_grasp_yaw_deg', 'minor_width_m')\n"
        "for k in core_keys:\n"
        "    assert k in m1, f'measure(None) missing {k}'\n"
        "    assert k in m2, f'measure(arm) missing {k}'\n"
        # gripper returns all documented keys and clamps out-of-range width
        "g = robot.gripper('left', 1.5)\n"
        "for k in ('ok', 'status', 'width', 'holding', 'contact', 'total_env_steps', 'reason'):\n"
        "    assert k in g, f'gripper missing {k}'\n"
        "assert g['ok'] is True\n"
        # triangulate accepts to_world dicts directly
        "tw1 = robot.to_world('cam_head', 320, 240)\n"
        "tw2 = robot.to_world('cam_left_wrist', 320, 240)\n"
        "tri = robot.triangulate([tw1, tw2])\n"
        "assert 'ok' in tri and 'rms_residual_m' in tri\n"
        # find and look return clear error key on bad view
        "f_bad = robot.find('obj', view='bad_cam')\n"
        "assert f_bad['ok'] is False and 'error' in f_bad\n"
        "l_bad = robot.look(view='bad_cam')\n"
        "assert l_bad['ok'] is False and 'error' in l_bad\n"
        # goto wraps yaw_deg > 180 cleanly and returns ok=True
        "gt = robot.goto('left', x=-0.15, y=-0.05, z=0.92, pitch_deg=0, roll_deg=0, yaw_deg=360.0)\n"
        "assert gt['ok'] is True and gt['status'] == 'reached'\n"
        "print('SDK_CONTRACT_OK')\n",
        ok_executor, vision, ok_skills, mem, obs, lambda a: obs, lambda: False,
    )
    assert r_schema.ok, f"SDK schema contract failed: {r_schema.error}"
    assert "SDK_CONTRACT_OK" in r_schema.stdout
    print("[PASS] test_sdk_contract_and_fail_fast")


if __name__ == "__main__":
    test_triangulation_exact_and_noisy()
    test_python_sandbox_security_and_persistence()
    test_sdk_contract_and_fail_fast()
