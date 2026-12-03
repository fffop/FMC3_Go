# FMC3_Go

Evaluation-only, **RGB-only** dual-arm manipulation agent for the **RoboDojo Agent Track** (`arx_x5`, `action_type=joint`, zero privileged simulator state, zero task-specific hardcoding, zero `*` compliance risk).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md).

## Architecture

`FMC3_Go` runs a frozen, task-agnostic Python-cell agent (`gemini-4-neon` brain + `gemini-robotics-er-2-preview` 2D pointing + local pure-RGB GPU perception) over RoboDojo's CuRobo kinematics:

```text
FMC3_Go/
├── deploy.py                    # Official XPolicyLab eval_one_episode entrypoint
├── deploy.yml                   # Policy & harness configuration
├── model.py                     # Lightweight WS stub server (satisfies XPolicyLab protocol)
├── eval.sh                      # Standard XPolicyLab evaluation launcher
├── setup_eval_policy_server.sh  # WS server launcher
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
├── tests/                       # Offline unit tests + 55-task compliance gate
└── docs/OPEN_LOGS.md            # Development & evaluation changelog
```

## Installation

Install Python dependencies into the evaluator environment and download the local pure-RGB perception weights (SAM 2.1 + MoGe-2):

```bash
bash policy/FMC3_Go/install.sh
bash policy/FMC3_Go/download_weights.sh
```

Set your Gemini API key before running:

```bash
export GEMINI_API_KEY=...
```

## Data Processing

Unsupported. `FMC3_Go` is an evaluation-only Agent Track policy with no dataset conversion step.

## Training

Unsupported. No policy training is performed; all perception models use public pre-trained weights and the high-level planner runs via API at evaluation time.

## Evaluation

Standard XPolicyLab harness entry:

```bash
bash policy/FMC3_Go/eval.sh \
  RoboDojo <task_name> frozen_v5_6_3 arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

Offline wiring check (no Isaac Sim required):

```bash
EVAL_ENV_TYPE=debug bash policy/FMC3_Go/eval.sh \
  RoboDojo <task_name> frozen_v5_6_3 arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

## Configuration

Environment variables read by `deploy.py`:

| Variable | Default | Role |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | API key for the VLM brain & 2D pointing model |
| `KEYPOSE_API_BASE` | `https://generativelanguage.googleapis.com/v1beta/openai` | OpenAI-compatible Gemini endpoint |
| `KEYPOSE_MODEL_NAME` | `gemini-4-neon` | High-level System-2 RUA reasoning model |
| `KEYPOSE_POINT_MODEL_NAME` | `gemini-robotics-er-2-preview` | Fast 2D embodied pointing specialist |
| `KEYPOSE_REASONING_EFFORT` | `medium` | Reasoning effort (`low` / `medium` / `high`) |
| `KEYPOSE_MAX_TURNS` | `60` | Maximum VLM turns per episode |
| `KEYPOSE_MAX_BUDGET_USD` | `1.0` | Hard per-episode API spend cap (USD) |

## Verification & Compliance

- **Strict Agent Track Compliance**: Pure RGB + proprioception only; zero simulator depth or ground-truth object poses; zero `TASK_ENV.task_name` inspection or test-time demo lookup; identical code, weights, and `FROZEN_SYSTEM_PROMPT` across all tasks; full per-episode state reset.
- Run all offline unit tests and the automated 55-task compliance gate:

```bash
for t in policy/FMC3_Go/tests/test_*.py; do
  python "$t"
done
```
