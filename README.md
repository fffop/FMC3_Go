# FMC3_Go

**Contributor:** FMC3 Team | **Track:** RoboDojo Agent Track (RGB-Only, Zero-Hardcoding) | **Embodiment:** ARX X5 Dual-Arm (`arx_x5`, `joint`) | **Version:** `frozen_v5_6_6`

`FMC3_Go` is an evaluation-only, **RGB-only** dual-arm manipulation agent for the RoboDojo Agent Track. It pairs a frozen, task-agnostic System-2 reasoning model (`gemini-4-neon`, `reasoning_effort=medium`) and a fast 2D embodied pointing specialist (`gemini-robotics-er-2-preview`) with local pure-RGB GPU perception (SAM 2.1 + MoGe-2) and RoboDojo's CuRobo kinematics inside an isolated per-episode Python sandbox. There is no VLA checkpoint, no task-specific routing, and no training entry.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Architecture

<p align="center">
  <img src="docs/architecture.jpg" alt="FMC3_Go Architecture" width="100%">
</p>

- **Dual-Model Reasoning & Grounding**: `gemini-4-neon` acts as the high-level code-writing planner over an orthogonal `robot.*` SDK inside an AST-validated Python sandbox (`core/python_sandbox.py`), while `gemini-robotics-er-2-preview` provides fast 2D visual pointing.
- **Pure-RGB Metric 3D Perception**: Combines local **SAM 2.1** segmentation (`core/sam_plugin.py`), **MoGe-2-ViT-L-Normal** monocular geometry (`core/moge_plugin.py`), zero-hardcoding RANSAC affine tabletop calibration (`core/mono_depth_plugin.py`), and active multi-view calibrated ray triangulation (`core/triangulation.py`) using head + wrist RGB cameras only.
- **Physical 6-DoF Grasp Synthesis & Active Spotter Vision**: Synthesizes and CuRobo-IK-verifies multi-style physical grasps (`thin`, `waist`, `side`, `rim`, `topdown` in `core/grasp_synthesizer.py`), supports 2D planar silhouette alignment (`core/shape_align.py`), and positions the idle arm as an oblique close-up spotter camera (`robot.look_at(..., mode="spotter")`).
- **Dual-Mode Motion Execution**: Translates TCP keyposes and synchronized dual-arm trajectories into collision-checked, time-aligned joint trajectories via RoboDojo's CuRobo planner (`core/curobo_adapter.py`, `core/motion_executor.py`, `core/pose_math.py`).

```text
FMC3_Go/
├── deploy.py                    # Official XPolicyLab eval_one_episode entrypoint
├── deploy.yml                   # Policy & harness configuration
├── model.py                     # Lightweight WS stub server (satisfies XPolicyLab protocol)
├── eval.sh                      # Standard XPolicyLab evaluation launcher
├── setup_eval_policy_server.sh  # WS policy server launcher
├── setup_eval_env_client.sh     # Eval client launcher
├── install.sh                   # Python dependency installer
├── download_weights.sh          # Downloads local pure-RGB weights (SAM 2.1 + MoGe-2)
├── core/
│   ├── agent_loop.py            # Frozen system prompt, context compiler & OpenAI tool loop
│   ├── python_sandbox.py        # AST-validated per-episode sandbox & orthogonal RobotCellProxy SDK
│   ├── pose_math.py             # Config-driven ARX X5 TCP <-> flange SE(3) kinematics & bounds
│   ├── motion_executor.py       # Dual-mode (joint + Cartesian TCP) time-aligned keypose executor
│   ├── curobo_adapter.py        # Robot-only CuRobo IK & collision-free joint planner adapter
│   ├── vision_tools.py          # Pure-RGB calibration, SAM 2.1 + MoGe-2 3D measurement & overlays
│   ├── moge_plugin.py           # Local MoGe-2-ViT-L-Normal metric 3D point/normal reconstruction
│   ├── mono_depth_plugin.py     # Zero-hardcoding RANSAC affine tabletop depth calibration
│   ├── sam_plugin.py            # Local SAM 2.1 interactive mask segmentation
│   ├── grasp_synthesizer.py     # Multi-style 6-DoF physical grasp proposals (thin/waist/side/rim/topdown)
│   ├── triangulation.py         # Active multi-view calibrated ray triangulation
│   ├── shape_align.py           # 2D SE(2) planar silhouette alignment (`robot.align_2d`)
│   ├── visual_servo.py          # Eye-in-hand wrist visual servoing
│   ├── skill_primitives.py      # Composable closed-loop manipulation primitives
│   └── memory_tool.py           # Ephemeral per-episode working memory (wiped on reset)
├── tests/                       # 13 offline unit test suites + 55-task compliance gate
└── docs/
    ├── architecture.jpg         # System architecture diagram
    └── OPEN_LOGS.md             # Development & evaluation changelog
```

## Installation

Install Python dependencies into the evaluator environment and download the local pure-RGB perception weights (SAM 2.1 + MoGe-2):

```bash
bash policy/FMC3_Go/install.sh
bash policy/FMC3_Go/download_weights.sh
```

Set `GEMINI_API_KEY` before evaluating:

```bash
export GEMINI_API_KEY=...
```

## Data Processing

Unsupported. `FMC3_Go` is an evaluation-only Agent Track adapter: `process_data.sh` is omitted and no dataset conversion is performed.

## Training

Unsupported. `train.sh` is omitted. All local perception models use public pre-trained weights, and high-level planning is performed at evaluation time via API.

## Evaluation

Standard XPolicyLab harness entry:

```bash
export GEMINI_API_KEY=...

bash policy/FMC3_Go/eval.sh \
  RoboDojo <task_name> frozen_v5_6_6 arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

- `action_type` must stay `joint`: TCP keyposes are the agent-facing abstraction, and RoboDojo executes the CuRobo planner's joint trajectory.
- `env_cfg_type` is `arx_x5`. `ckpt_name` is a version tag (`frozen_v5_6_6`); no VLA weights are loaded by the WS stub server.
- Batch evaluation (`eval_batch: false`) is not supported. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [XPolicyLab README](../../README.md).

Offline wiring check (no Isaac Sim required):

```bash
EVAL_ENV_TYPE=debug bash policy/FMC3_Go/eval.sh \
  RoboDojo <task_name> frozen_v5_6_6 arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

## Configuration

Extra `deploy.yml` keys beyond the shared set:

| Key | Default | Role |
| --- | --- | --- |
| `ckpt_name` | `frozen_v5_6_6` | Release tag for evaluation tracking |
| `request_timeout_s` | `1800` | Per-episode WS request timeout (seconds) |
| `result_dir` | `"./results/fmc3_go/"` | Default evaluation output directory |
| `obs_transform_pipeline` | `"xspark-v1.0"` | Observation transform pipeline tag |

Runtime overrides (environment variables read by `deploy.py`):

| Variable | Default | Role |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | API key for the VLM brain & 2D pointing specialist |
| `KEYPOSE_API_BASE` | `https://generativelanguage.googleapis.com/v1beta/openai` | OpenAI-compatible Gemini endpoint |
| `KEYPOSE_MODEL_NAME` | `gemini-4-neon` | High-level System-2 RUA reasoning model |
| `KEYPOSE_POINT_MODEL_NAME` | `gemini-robotics-er-2-preview` | Fast 2D embodied pointing specialist |
| `KEYPOSE_REASONING_EFFORT` | `medium` | Reasoning effort (`low` / `medium` / `high`) |
| `KEYPOSE_MAX_TURNS` | `60` | Maximum VLM turns per episode |
| `KEYPOSE_MAX_BUDGET_USD` | `1.0` | Hard per-episode API spend cap (USD) |

## Verification & Compliance

`FMC3_Go` is engineered for **strict RoboDojo Agent Track compliance (zero `*` risk)**:
- Pure RGB + robot proprioception only; zero simulator depth or ground-truth object poses.
- Zero `TASK_ENV.task_name` inspection and zero test-time external demonstration lookup.
- Identical codebase, weights, and `FROZEN_SYSTEM_PROMPT` across all tasks, with full per-episode state reset.

Run all 13 offline unit test suites and the automated 55-task compliance gate:

```bash
for t in policy/FMC3_Go/tests/test_*.py; do
  python "$t"
done
```

## Notes

- All 3D object coordinates and surface normals are reconstructed purely from RGB frames and calibrated camera extrinsics.
- Data processing and training are unsupported.
- A live simulation episode requires a RoboDojo evaluator environment with CuRobo, local SAM 2.1 + MoGe-2 weights (`download_weights.sh`), and `GEMINI_API_KEY`.
