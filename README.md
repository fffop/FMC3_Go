# FMC3-Go (RoboDojo Agent Track — Compliant Architecture)

**FMC3-Go** is a frozen, task-agnostic, tool-calling sparse-keypose manipulation agent for dual-arm robotics on RoboDojo.

## Architecture
- `core/pose_math.py`: Config-driven SE(3) grasp-point (TCP) <-> flange kinematics, gimbal-lock-free top-down relative Euler angles, SLERP + minimum-jerk interpolation, tool-axis symmetry, and dual-arm TCP clearance checks.
- `core/motion_executor.py`: Dual-mode (`joint` + `cartesian` TCP SE(3)) sparse keypose executor with 180° parallel-jaw symmetry, bimanual time-alignment, PD settling, gripper dwell, grasp-milestone reporting, empty-grasp early abort, online stall abort, and pure `action_type: joint` output.
- `core/curobo_adapter.py`: Robot-only CuRobo IK/path/cspace planner adapter (zero scene object/mesh access).
- `core/vision_tools.py` + `core/moge_plugin.py` + `core/grasp_synthesizer.py` + `core/sam_plugin.py` + `core/mono_depth_plugin.py`: Pure-RGB `crop_zoom`, analytic ARX X5 + FK wrist camera calibration, **MoGe-2 (`Ruicheng/moge-2-vitl-normal`)** metric 3D geometry & native surface normals with exact `fov_x` and 0-px ray unprojection, **physical 3D antipodal & collision-checked grasp synthesis**, SAM2.1 segmentation, mono-depth fallback, and MOKA-style visual target & finger-pad contact overlay (zero simulator ground-truth depth).
- `core/demo_reader.py`: Ephemeral test-time official demo video keyframe reader (visual only, never actions, wiped on `reset()`).
- `core/memory_tool.py`: Ephemeral per-episode working scratchpad (wiped on `reset()`).
- `core/agent_loop.py`: Frozen task-agnostic `FROZEN_SYSTEM_PROMPT`, state-centric context compiler, and orthogonal OpenAI-format tools.

## Verification & Compliance
Run all offline unit tests and the automated compliance gate:
```bash
for t in tests/test_*.py; do
  python "$t"
done
```
See [OPEN_LOGS.md](OPEN_LOGS.md) for the complete chronological development log.
