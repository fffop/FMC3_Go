# Keypose Agent (RoboDojo Agent Track — Compliant Architecture)

A frozen, task-agnostic, SOLVE-style sparse keypose tool-calling agent for dual-arm robotic manipulation on RoboDojo.

## Architecture
- `core/pose_math.py`: Config-driven SE(3) grasp-point <-> flange kinematics, gimbal-lock-free top-down relative Euler angles, SLERP + minimum-jerk interpolation, tool-axis offsets, and dual-arm TCP clearance checks.
- `core/motion_executor.py`: Dual-mode (`joint` + `cartesian`) sparse keypose executor with bimanual time-alignment, gripper dwell, online stall abort, and pure `action_type: joint` output.
- `core/curobo_adapter.py`: Robot-only CuRobo IK/path planner adapter (zero scene object/mesh access).
- `core/vision_tools.py`: Pure-RGB `crop_zoom`, grid overlay, ray-plane lifting, and two-view triangulation.
- `core/demo_reader.py`: Ephemeral test-time official demo video keyframe reader (visual only, never actions, wiped on `reset()`).
- `core/memory_tool.py`: Ephemeral per-episode working scratchpad (wiped on `reset()`).
- `core/agent_loop.py`: Frozen task-agnostic `FROZEN_SYSTEM_PROMPT` and 6 orthogonal OpenAI-format tools.

## Verification & Compliance
Run offline unit tests and the automated compliance gate:
```bash
for t in test_pose_math.py test_motion_executor.py test_vision_tools.py test_demo_and_memory.py test_agent_loop.py test_compliance.py; do
  python tests/$t
done
```
See [OPEN_LOGS.md](OPEN_LOGS.md) for the complete chronological development log.
