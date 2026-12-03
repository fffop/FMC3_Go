# FMC3-Go — Development & Evaluation Open Logs

> Maintained from Day 1 in strict compliance with RoboDojo Agent Track Rules (Rule 5: Open Logs & Anti-Cheating Protocol).
> No simulator ground-truth, no hidden checker details, and no RoboDojo rollout-feedback tuning are ever logged or fed back into the agent.

## Hard Compliance Invariants
- Single frozen, task-agnostic system across all tasks (identical weights, System Prompt, Harness, and general tool library).
- Zero task-specific routing, guides, recipes, hidden checker thresholds, or pre-written single-task programs.
- Zero offline distillation or trajectory replay of official demonstration data.
- Ephemeral per-episode state: `reset()` completely clears working memory and any test-time demo inspection buffers.
- No RoboDojo rollout-feedback optimization (no RL, prompt tuning, or model selection driven by RoboDojo layout scores/failures).

---

## Change Log

### 2026-11-30 — v0.1.0: Project Initialization, Automated Compliance Gate & Module 1 (`pose_math.py`)
- **Created**:
  - `OPEN_LOGS.md` (this file).
  - `tests/test_compliance.py`: Automated static compliance scanner checking all policy files for forbidden task-name references, per-task routing, recipe/guide directories, manual `cv2.imdecode` / BGR-RGB hacks, and forbidden disk persistence.
  - `core/pose_math.py`: Pure, task-agnostic SE(3) kinematics utility for dual-arm ARX X5 embodiment:
    - Grasp-point (finger-pad center, `GRASP_POINT_OFFSET_M = 0.1501 m` along flange `+x`, derived strictly from public URDF geometry) <-> wrist flange (`link6`) pose conversion.
    - Gimbal-lock-free orientation representation relative to canonical top-down grasp `TOP_DOWN_QUAT_WXYZ = (0.5, -0.5, 0.5, 0.5)` using `(pitch_deg, roll_deg, yaw_deg)` with `roll_deg in [-90, 90]`.
    - Embodiment-level workspace reach & bounds validation.
  - `tests/test_pose_math.py`: Offline mathematical unit tests (round-trip SE(3) invertibility `< 1e-6`, singularity-free top-down orientation, grasp-point offset geometry, bounds checks).
- **Verification**: Offline unit tests + automated compliance scan only (zero RoboDojo rollouts).

### 2026-11-30 — v0.1.1: Upgraded Module 1 (`pose_math.py`) to Industry Standard
- **Added**:
  - `EmbodimentGeometry` dataclass for config-driven dual-arm kinematics (decoupled from hardcoded constants).
  - Bidirectional `world_xyz_to_robot_xyz` / `robot_xyz_to_world_xyz` robot-centric frame conversion (`+x` forward, `+y` left, `+z` above tabletop).
  - Shortest-arc quaternion `quat_slerp`, 5th-order `minimum_jerk_alpha`, and SE(3) `interpolate_pose7`.
  - Tool-frame SE(3) translation `offset_along_tool_axis` and `make_pre_grasp_pose` for arbitrary approach angles.
  - Dual-arm TCP clearance check `check_bimanual_clearance` and pure kinematic `choose_preferred_arm`.
- **Verification**: Expanded `tests/test_pose_math.py` to 8 offline test groups + `tests/test_compliance.py` (0 violations).

### 2026-11-30 — v0.2.0: Implemented Module 2 (`core/motion_executor.py`)
- **Created**:
  - `core/motion_executor.py`: SOLVE-style sparse ordered 6-DoF keypose executor with decoupled `PlannerBackend` protocol:
    - Dual-mode planning: `"joint"` (collision-free joint path + minimum-jerk resampling) and `"cartesian"` (SE(3) straight-line SLERP + continuous-seed IK with jump guard).
    - Bimanual trajectory time-alignment (`N = max(N_L, N_R)`).
    - Post-arrival gripper actuation with configurable physical dwell (`gripper_dwell_steps`).
    - Pre-execution bounds + dual-arm TCP clearance checks and online stall detection returning structured `ExecutionReport`.
    - Emits strictly compliant RoboDojo `action_type: joint` action dictionaries.
  - `tests/test_motion_executor.py`: Offline unit tests with MockPlanner & MockSim (joint+cartesian keypose chain, gripper dwell, bimanual sync, self-collision guard, bounds/IK rejection, online stall abort).
- **Verification**: Offline unit tests + automated compliance gate (`0 violations`).

### 2026-11-30 — v0.3.0: Hardened Compliance Gate & Implemented Module 3 (`core/vision_tools.py`)
- **Updated**:
  - `tests/test_compliance.py`: Added static checks blocking `env.scene`, `root_pos_w`, `body_pos_w`, `reward_manager`, and `run_reward` inside the policy.
- **Created**:
  - `core/vision_tools.py`: Pure-RGB, task-agnostic perception & 3D lifting toolkit:
    - `crop_zoom_rgb`, `annotate_grid_rgb`, `encode_rgb_jpeg_data_url` (strictly RGB, zero `cv2.imdecode` or BGR flips).
    - `pixel_to_world_ray`, `ray_plane_intersect_world` (calibrated tabletop lifting), and `triangulate_two_views_world` (linear two-view triangulation for arbitrary elevated 3D objects without depth sensors).
    - `VisionToolkit` decoupling VLM pointing callbacks from geometric 3D lifting.
  - `tests/test_vision_tools.py`: Synthetic projective geometry & toolkit unit tests (`< 1e-6 m` ray-plane & two-view triangulation accuracy).
- **Verification**: Offline unit tests + automated compliance gate (`0 violations`); Module 2 real-sim open-air kinematics verification running in parallel via subagent.

### 2026-11-30 — v0.4.0: Implemented Module 4 (`core/demo_reader.py`) & Module 5 (`core/memory_tool.py`)
- **Created**:
  - `core/demo_reader.py`: Ephemeral test-time official demo video keyframe reader (reads visual keyframes ONLY, never action trajectories, never caches to disk, wiped on `reset()`).
  - `core/memory_tool.py`: Ephemeral per-episode structured scratchpad (`set`, `get`, `append_event`, `list`) wiped cleanly on `reset()`.
  - `tests/test_demo_and_memory.py`: Offline unit tests verifying sampling accuracy, ring-buffer bounds, and strict `reset()` isolation.
- **Verification**: Offline unit tests + automated compliance gate (`0 violations`).

### 2026-11-30 — v0.5.0: Completed Module 6 (`core/agent_loop.py`), `curobo_adapter.py` & XPolicyLab Official Adapter
- **Created**:
  - `core/agent_loop.py`: Single frozen, task-agnostic `FROZEN_SYSTEM_PROMPT` + 6 orthogonal OpenAI function-calling tools (`observe`, `crop_zoom`, `locate_3d`, `inspect_demo_test_time`, `execute_keyposes`, `episode_memory`) + strict per-episode `reset()`.
  - `core/curobo_adapter.py`: Robot-only CuRobo `PlannerBackend` adapter (`plan_joint_path` + `solve_ik`, zero scene object/mesh access).
  - XPolicyLab official adapter files: `__init__.py`, `README.md`, `deploy.yml` (`protocol: ws`, `action_type: joint`), `model.py`, `deploy.py`, `eval.sh`, `setup_eval_policy_server.sh`, `setup_eval_env_client.sh`, `install.sh`.
  - `tests/test_agent_loop.py`: Offline end-to-end tool-calling & reset-isolation unit test.
- **Verification**: `bash -n`, `py_compile`, all 5 offline module unit tests, and automated compliance gate (`0 violations`).

### 2026-11-30 — v0.6.0: Industry-Standard Review & Upgrades Across Modules 3–6
- **Upgraded**:
  - `core/vision_tools.py`: Added `project_world_to_pixel` and AxisGuide + Set-of-Mark `render_axis_and_tcp_overlay_rgb` (+X/+Y/+Z world triad + L/R TCP projections from calibration & proprioception only).
  - `core/demo_reader.py`: Upgraded keyframe extraction to visual change-point energy selection (`strategy="change_point"` default) so critical manipulation transitions are captured without ever reading demo action trajectories.
  - `core/memory_tool.py`: Added structured subgoal plan tracking (`set_plan`, `mark_step`) alongside key-value and event buffers (all wiped on `reset()`).
  - `core/agent_loop.py` & `deploy.py`: Wired `make_vlm_point_fn(vlm_cfg)` directly into `VisionToolkit`, enabled automatic AxisGuide/TCP overlay on `cam_head` when calibration is present, and added explicit post-execution visual verification cues.
- **Verification**: Updated offline unit tests + automated compliance gate (`0 violations`).

### 2026-11-30 — v0.6.1: Fixed XPolicyLab Server Adapter Bugs Caught by WS Protocol Verifier
- **Fixed**:
  - `model.py`: Changed `super().__init__(deploy_cfg)` to `super().__init__(); self.deploy_cfg = deploy_cfg` to match `ModelTemplate.__init__(self)`.
  - `setup_eval_policy_server.sh`: Updated to official 10-positional-arg `--config_path ... --overrides ...` invocation matching `XPolicyLab/setup_policy_server.py`.
- **Verification**: Module 2 real-sim CuRobo open-air verification PASSED (`3/3` keyposes reached in 36 steps, `2.7 mm` / `0.02 deg` tracking error); Module 4&5 real-MP4 & isolation verification PASSED; re-running XPolicyLab WS protocol round-trip.

### 2026-11-30 — v0.6.2: Added Pluggable SAM-Mask Metric 3D PCA (`extract_mask_grasp_geometry`)
- **Added**:
  - `core/vision_tools.py`: `extract_mask_grasp_geometry(mask_bool, calib, plane_z_w)` projects 2D segmentation masks (e.g., SAM 2.1 Tiny from `/mnt/FermiBotNas/huggingface/models/facebook/sam2.1-hiera-tiny`) into metric world coordinates before PCA to compute perspective-free `recommended_grasp_yaw_deg`, `minor_width_m`, and `major_length_m`; added optional `segment_fn` plugin hook in `VisionToolkit`.
- **Verification**: Synthetic oblique-view elongated object PCA unit test (`< 1.5°` yaw error, `< 5 mm` width error) + compliance gate (`0 violations`).

## v0.7.0 (2026-11-30) — Local SAM2.1-Tiny Plugin & Gemini ER-2 Budget Guards
- Added optional local pure-RGB point-prompted segmentation plugin (`core/sam_plugin.py`, `SAM21Segmenter`) backed by HuggingFace `transformers` (`Sam2Model` / `Sam2Processor`, `local_files_only=True`, BF16 CUDA) reading `/mnt/FermiBotNas/huggingface/models/facebook/sam2.1-hiera-tiny`, wired into `deploy.py` (`VisionToolkit.segment_fn`) for metric world-space PCA grasp yaw & jaw-width extraction.
- Upgraded `VLMClientConfig` and `default_openai_chat_fn` in `core/agent_loop.py` for `gemini-robotics-er-2-preview` (with OpenAI-compatible switching to `gemini-3-flash-preview` or local vLLM): added `reasoning_effort="low"`, `VLMUsageTracker` with hard `max_budget_usd` cap, `Retry-After` aware 429/5xx backoff, and omitted empty `tools`/`tool_choice` payloads on 2D pointing calls.
- Added unit tests in `tests/test_sam_plugin.py` (real GPU SAM2.1-Tiny inference + end-to-end `VisionToolkit.locate_on_plane` PCA geometry verification).
- Verification: Offline unit tests + SAM2.1 GPU test + `tests/test_compliance.py` static compliance gate. Zero RoboDojo rollout feedback used.

## v0.7.1 (2026-11-30) — Default Reasoning Effort Medium
- Updated default `VLMClientConfig.reasoning_effort` and `deploy.py` `KEYPOSE_REASONING_EFFORT` default from `"low"` to `"medium"` for stronger spatial & long-horizon reasoning.
- Compliance gate verified: 0 violations.

## v0.7.2 (2026-11-30) — Paid Gemini ER-2 Live Smoke & Official `EVAL_ENV_TYPE=debug` Pass
- Aligned `eval.sh` and `setup_eval_env_client.sh` with the official 10-arg XPolicyLab runner convention; added offline `TestEnv` `model_client.call(...)` path in `deploy.py` when `robot_manager` is absent (`EVAL_ENV_TYPE=debug`).
- Live paid `gemini-robotics-er-2-preview` (`reasoning_effort="medium"`) smoke check: 6-tool schema call (`3.29s`) + `VisionToolkit.locate_on_plane` 2D pointing (`4.74s`) both passed, total spend `\$0.00357`.
- Official XPolicyLab closed-loop verification:
  - `EVAL_ENV_TYPE=debug` (plain): `[MAIN] eval finished` (10/10 episodes, exit 0).
  - `EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1`: `[MAIN] eval finished` (10/10 episodes, exit 0).
- Compliance gate (`tests/test_compliance.py`): 0 violations.

## v1.0.0 (2026-11-30) — Frozen Evaluation Candidate
- Added pure read-only per-turn stdout progress logging and optional diagnostic `KEYPOSE_LIVE_FRAME_PATH` snapshot output in `core/agent_loop.py` (never read back by the agent).
- Frozen `ckpt_name: frozen_v1_0` in `deploy.yml` with `gemini-robotics-er-2-preview` (`reasoning_effort="medium"`), local `SAM2.1-Tiny` (`segment_fn`), and robot-only CuRobo + SLERP Cartesian `KeyposeMotionExecutor`.
- All 7 offline/GPU unit test suites + real-sim Modules 1/2/3/4/5/6 + `EVAL_ENV_TYPE=debug` (plain & encoded) + `tests/test_compliance.py` (0 violations) verified BEFORE any RoboDojo benchmark evaluation.

## v1.0.1 (2026-11-30) — Optional Read-Only API I/O Trace Logging
- Added optional `KEYPOSE_TRACE_LOG_PATH` JSONL diagnostic trace output in `core/agent_loop.py` (disabled by default, write-only, never read back by the agent) to inspect exact API requests/tool results sent and API responses/tool calls received. Zero change to agent prompt, tools, or behavior.
- Verified `tests/test_agent_loop.py` and `tests/test_compliance.py` (0 violations).

## v1.1.0 (2026-11-30) — General Kinematics & Gripper Clamping Engineering Fixes
- Fixed `KeyposeMotionExecutor` (`core/motion_executor.py`) to:
  1. Maintain clamping force during arm transit when the keypose specifies a tighter/closed gripper target (instead of commanding the measured opening width during transit and only closing after arrival).
  2. Measure `pos_err_m` and stall progress at the finger-pad **grasp point** (`meas_gp`) rather than the wrist flange (`meas_f7`).
  3. Include a generic kinematic hint on `ik_failed` when `abs(pitch_deg) > 45` (near-horizontal wrist).
- Clarified two universal manipulation conventions in `FROZEN_SYSTEM_PROMPT` (`core/agent_loop.py`): explicit `pitch_deg=0, roll_deg=0` for top-down grasps (not copying `pitch_deg=90` horizontal home pose), and keeping `gripper=0.0` while carrying objects to maintain clamping force.
- Updated `deploy.yml` `ckpt_name: frozen_v1_1`.
- Verification: All 7 unit test suites + `tests/test_compliance.py` (0 violations).

## v1.2.0 (2026-11-30) — RGB-D Depth Unprojection & Engineering Hardening
- Upgraded `VisionToolkit.locate_on_plane` & `extract_mask_grasp_geometry` (`core/vision_tools.py`) to unproject official `obs["vision"]["cam_head"]["depth"]` (`distance_to_image_plane`, per `XPolicyLab/README.md:360`) with robust median/percentile filtering in SAM2.1 masks, eliminating perspective parallax on elevated objects while falling back gracefully to ray-plane intersection when depth is absent.
- Hardened `KeyposeMotionExecutor` (`core/motion_executor.py`) with persistent `_last_gripper_cmd` state + `reset()` so omitted (`None`) gripper fields never revert to measured opening widths and never drop clamping force during transit.
- Hardened `KeyposeAgentLoop` (`core/agent_loop.py`): caught malformed tool JSON arguments and VLM/budget exceptions cleanly; changed `observe`/`execute_keyposes` image accumulation from `=` to `.extend()` so multi-tool turns preserve all images; added `aux_view` (`auto`/`cam_left_wrist`/`cam_right_wrist`) to `locate_3d(mode="two_views")`.
- Hardened `deploy.py` & `install.sh`: process-wide singleton cache for `SAM21Segmenter` (loads once per process); default per-episode budget cap `KEYPOSE_MAX_BUDGET_USD=1.5`; `try/except` around `agent.run_episode` so single-episode errors never abort multi-episode evaluation; actual image `(H, W)` dimensions used in `_extract_calibrations`; explicit guard in `eval_one_episode_batch` when `num_envs > 1`; accurate dependency checks in `install.sh`.
- Updated `deploy.yml` `ckpt_name: frozen_v1_2`.
- Verification: Full unit test suite + `tests/test_compliance.py` (0 violations).

## v1.2.1 (2026-11-30) — Pure-RGB Monocular Depth Plugin (Zero Simulator Depth)
- Removed all reads of simulator `obs["vision"][...]["depth"]` per official XPolicyLab PR #151 maintainer ruling and added permanent static compliance bans (`["depth"]`, `.get("depth")`, `arx_x5_rgbd`) in `tests/test_compliance.py`.
- Added pure-RGB monocular metric depth plugin (`core/mono_depth_plugin.py`, `Depth-Anything-V2-Metric-Indoor-Small-hf`, CUDA, same-frame cache, process-wide singleton in `deploy.py`, toggleable via `KEYPOSE_ENABLE_MONO_DEPTH=1/0`) with pure-RGB tabletop multiplicative scale self-calibration (`p35(d_geom / d_pred)` against public `z=0.765m` workspace plane).
- Verified on real RoboDojo RGB frame: tabletop `z=0.7662m` (`1.2 mm` vs `0.765m`), low cube `[-0.001, -0.1289, 0.7836]`, elevated object `z=0.8323m` (eliminating oblique parallax with 100% pure RGB).
- Verified full unit tests + `tests/test_compliance.py` (0 violations).

## v1.3.0 (2026-11-30) — Zero `camera_manager` FK Calibration, Unified `z=0.765`, Pinned HF Weights (`frozen_v1_3`)
- Replaced internal `TASK_ENV.camera_manager` reads with pure analytic `build_arx_x5_calibrations(obs)` in `core/vision_tools.py` (fixed public stock ARX X5 head camera constants + dynamic FK wrist camera extrinsics recomputed from `obs["state"]["{arm}_ee_pose"]` on every step, fixing stale wrist extrinsics after arm motion). Added permanent `\bcamera_manager\b` ban in `tests/test_compliance.py`.
- Unified tabletop height default to `ARX_X5_TABLE_Z_W = 0.765` across `core/vision_tools.py` and `core/agent_loop.py` (eliminating the `0.78` vs `0.765` mismatch).
- Added Rule-7 reproducible `download_weights.sh` pinning immutable HF revisions (`facebook/sam2.1-hiera-tiny@de431c4043854a71d8101e17995dfe596bf101a5` and `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf@8078d68a9c75a972131914f6afd0c1723be0da7f`), updated `core/sam_plugin.py`, `core/mono_depth_plugin.py`, and `install.sh` for portable weight resolution.
- Aligned `deploy.yml` `ckpt_name: frozen_v1_3` with `OPEN_LOGS.md` `v1.3.0`.
- Verified all unit tests + FK calibration check + `tests/test_compliance.py` (0 violations).

## v1.3.1 (2026-11-30) — Long-Horizon Turn Budget & Parallel `locate_3d` (`frozen_v1_3_1`)
- Raised default `KEYPOSE_MAX_TURNS` in `deploy.py` from `25` to `60` so long-horizon multi-stage tasks are not cut off early (short tasks still terminate immediately on `is_done_fn()`).
- Added a general parallel tool-calling note in `FROZEN_SYSTEM_PROMPT` (`core/agent_loop.py`) allowing multiple independent `locate_3d` calls in a single turn to reduce turns and image token overhead.
- Aligned `deploy.yml` `ckpt_name: frozen_v1_3_1`. Compliance gate verified: 0 violations.

## v1.4.0 (2026-11-30) — Kinematics & Control Foundation Overhaul (`frozen_v1_4_0`)
- Upgraded `core/pose_math.py`:
  - Added SE(3) TCP helpers (`flange_pose7_to_tcp_pose7`, `tcp_pose7_to_flange_pose7`) and tool-axis symmetry helper `rotate_flange_pose7_about_tool_axis`.
  - Tightened `EmbodimentGeometry` reach validation to match `X5A.urdf` shoulder-to-flange kinematics (`shoulder_z_offset_m=0.1005`, `max_flange_reach_m=0.62`, `max_grasp_reach_m=0.72`).
- Upgraded `core/curobo_adapter.py`:
  - Added `plan_joint_to_joint` (`plan_cspace`) support and explicit `position_error`/`rotation_error` filtering in `solve_ik`.
- Upgraded `core/motion_executor.py`:
  - Switched `mode="cartesian"` interpolation from wrist flange space to **TCP (grasp-point) SE(3) space** so rotations pivot cleanly around the fingertips rather than swinging on a 15 cm arc.
  - Added 180° parallel-jaw tool-axis symmetry and `solve_ik` + `plan_joint_to_joint` fallback in `mode="joint"` (with distinct `IK-unreachable` vs `no collision-free path` diagnostics).
  - Added post-trajectory PD settling (`max_settle_steps=6`) and held commanded terminal joint targets `hold_q` (not sagging measured `cur_q2`) throughout gripper ramp + dwell.
  - Made stall detection mode-aware (joint-motion jam detection in `mode="joint"` so curved collision-free paths do not false-stall; straight-line goal progress in `mode="cartesian"`).
  - Added hardware-level proprioceptive `gripper_contact` (`closed_empty` | `holding` | `open`) in `ExecutionReport`.
- Expanded `tests/test_motion_executor.py` to 6 test groups covering TCP pivot invariance, 180° symmetry, curved joint paths, PD settling, commanded dwell hold, and gripper contact states.
- Aligned `deploy.yml` and `setup_eval_policy_server.sh` default `ckpt_name` to `frozen_v1_4_0`. All 7 test suites + `tests/test_compliance.py` (0 violations) passed.

## v1.4.1 (2026-11-30) — Vision & Full Toolchain Generality Audit (`frozen_v1_4_1`)
- Fixed 4 general computer-vision / geometry bugs across the vision toolchain:
  1. `core/vision_tools.py` (`extract_mask_grasp_geometry`): Fixed 90° grasp-yaw bug (`recommended_grasp_yaw_deg = wrap_90(major_yaw + 90°)`) so ARX X5 parallel fingers (`flange +y`, world `-X` at `yaw=0`) actually pinch across the narrow minor axis instead of along the major axis; added `z_top_w` (`p95(P[:, 2])`) to `VisionLocationResult`.
  2. `core/sam_plugin.py` (`SAM21Segmenter`): Filtered out candidate masks that do not contain prompt pixel `(u, v)` or exceed `max_mask_area_frac=0.25` (preventing whole-tabletop masks from overwriting 3D object centroids).
  3. `core/vision_tools.py` (`locate_two_views`) + `core/agent_loop.py`: Added geometric outlier rejection (`max_ray_separation_m=0.02`, workspace `z_bounds_w=(0.70, 1.35)`) with automatic fallback to single-view mono-depth/plane localization.
  4. `core/mono_depth_plugin.py` (`calibrate_mono_depth_to_table`): Switched tabletop scale calibration percentile from `p35` to `p20` for stability when foreground arms occlude part of the table.
- Fixed 2 general tool-orchestration bugs found during full toolchain audit (`core/demo_reader.py`, `core/agent_loop.py`):
  1. Omit `inspect_demo_test_time` from the advertised tool schema when `demo_reader.is_available` is `False` (no configured official demo directory).
  2. Guard `_prune_old_images` against emitting empty `content: []` on image-only user turns (e.g. `crop_zoom`).
- Expanded `tests/test_vision_tools.py` (verifying 3D finger-axis orthogonality to major axis, two-view outlier rejection, dynamic FK wrist updates, and 35%-occluded mono-depth calibration). All 7 test suites + `tests/test_compliance.py` (0 violations) passed.

## v1.5.0 (2026-11-30) — State-Centric Context Compiler, MOKA Visual Feedback & Grasp Checkpoints (`frozen_v1_5_0`)
- Upgraded `core/motion_executor.py`:
  - Added per-keypose `grasp_events` milestone reporting (`keypose_idx`, `arm`, `action`, `cmd`, `measured`, `contact`) in `ExecutionReport` so multi-step keypose batches never hide intermediate grasp outcomes.
  - Added smart empty-grasp early abort (`status="grasp_missed"`, `abort_on_empty_grasp=True`): aborts remaining transport/release keyposes if an explicit close transitions to `closed_empty` (`< 0.03`) in a close->open batch, while never false-aborting closed-fist pushing sequences (no later open).
- Upgraded `core/vision_tools.py`:
  - Added MOKA-style visual feedback renderer `render_located_targets_overlay_rgb` projecting located 3D target centroids, numbered labels, and recommended parallel-jaw finger-opening axes back onto `cam_head`.
- Upgraded `core/agent_loop.py`:
  - Replaced raw chat accumulation with a state-centric context compiler (`_compile_messages_for_api`): fixed Task Anchor + compressed earlier-turn summaries (tagging earlier `locate_3d` calls as `STALE` after physical motion) + working memory + last `keep_recent_turns=2` turns + fresh 3-camera views (plus 1 pre-action `cam_head` before/after comparison frame on motion turns).
  - Attached 1 annotated `locate_3d_overlay` summary image after `locate_3d` turns so the VLM visually verifies every 3D point and grasp axis.
  - Raised `VLMClientConfig.max_tokens` from `2048` to `4096` to prevent mid-reasoning truncation under `reasoning_effort="medium"`.
- Expanded `tests/test_motion_executor.py` (7 groups), `tests/test_vision_tools.py` (5 groups), and `tests/test_agent_loop.py` (2 groups). All 7 test suites + `tests/test_compliance.py` (0 violations) passed.

## v2.0.0 (2026-11-30) — Multi-View 3D Reconstruction (`VGGT-1B`) + Physical Antipodal Grasp Foundation (`frozen_v2_0_0`)
- Renamed policy package & brand to **FMC3-Go** (`XPolicyLab/policy/FMC3_Go`, standalone git repository).
- Added `core/vggt_plugin.py`:
  - Joint 3-view (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) feed-forward 3D reconstruction via pinned `facebook/VGGT-1B@860abec7937da0a4c03c41d3c269c366e82abdf9` (BF16 CUDA, per-observation cached).
  - Closed-form Sim(3) alignment (`compute_sim3_from_camera_poses`) anchoring VGGT's predicted camera extrinsics to exact robot-FK camera poses (`T_cam_to_world`) for true metric scale and fused multi-view world point clouds (zero simulator depth).
- Added `core/grasp_synthesizer.py`:
  - First-principles 3D parallel-jaw grasp synthesis (`synthesize_topdown_grasp`) replacing naive 2D mask PCA: local k-NN PCA outward normals, multi-height × multi-yaw antipodal force-closure scoring, volumetric midpoint centering, 3D finger-pad collision checking against surrounding scene + tabletop, and mid-body vertical stability preference.
- Integrated into `core/vision_tools.py` (`VisionToolkit.locate_3d_multiview` + exact 3D finger-pad contact points in MOKA visual overlay), `core/agent_loop.py`, `deploy.py`, `install.sh`, and `download_weights.sh` (Rule 7 pinned revisions).
- Added `tests/test_grasp_synthesizer.py` and `tests/test_vggt_plugin.py`. All 9 test suites + `tests/test_compliance.py` (0 violations) passed.

## v2.1.0 (2026-11-30) — MoGe-2 Metric 3D Geometry + Native Surface Normals Foundation (`frozen_v2_1_0`)
- Added `core/moge_plugin.py` using pinned `Ruicheng/moge-2-vitl-normal@cb0e8bbd6b1e243589717c78e750b1ba4c093acf`:
  - Passes exact known camera `fov_x` from `calib.K`, verifies metric scale against rigid tabletop `z=0.765m`, and unprojects through exact `calib.K` + `T_cam_to_world` (0.0-px ray reprojection error, sharp small-object 3D relief).
  - Outputs dense world-frame outward **surface normals** (`normal_maps_w`) directly into `core/grasp_synthesizer.py` for clean antipodal force-closure scoring without noisy k-NN normal estimation.
- Switched primary 3D geometry backbone in `deploy.py` from `VGGT-1B` (which flattened small 10cm tabletop object relief by ~35–40%) to `MoGe-2-ViT-L-Normal` (4x smaller, ~3x faster, native normals).
- Updated `core/grasp_synthesizer.py`, `core/vision_tools.py`, `core/agent_loop.py`, `download_weights.sh`, `install.sh`, `deploy.yml`, and `setup_eval_policy_server.sh` (`frozen_v2_1_0`).
- Added `tests/test_moge_plugin.py`. All 10 test suites + `tests/test_compliance.py` (0 violations) passed.

## v3.0.0 (2026-11-30) — Coarse-to-Fine Eye-in-Hand Visual Servoing & Closed-Loop Skill Primitives (`frozen_v3_0_0`)
- Added `core/visual_servo.py` (`EyeInHandVisualServo`):
  - Closes the XY centering loop using live close-range wrist cameras (`cam_left_wrist` / `cam_right_wrist`, ~0.2 mm/px at 10 cm hover) with 1-shot VLM pointing + local SAM2.1 mask re-centering (zero extra VLM calls on iterations 1..K), driving far-field 2–3 cm depth errors down to `< 3 mm` before vertical descent.
- Added `core/skill_primitives.py` (`ManipulationSkills`):
  - Clean System 2 / System 1 decoupling with 3 universal closed-loop physical skills: `pick_object` (coarse hover + eye-in-hand servo + slow descent + lift holding check), `place_object` (orientation-preserving level TCP transit + held-object bottom clearance + gentle release), and `push_or_slide`, while retaining `execute_keyposes` as a universal 6-DoF escape hatch.
- Upgraded `core/motion_executor.py` with orientation-preserving TCP Cartesian transit while holding an object (prevents unconstrained joint-space wrist arcs from tilting/flipping held cups/bowls).
- Upgraded `core/grasp_synthesizer.py` to anchor tabletop-resting object bases to `table_z_w` (preventing oblique-view rim bias).
- Wired into `core/agent_loop.py`, `deploy.yml`, and `setup_eval_policy_server.sh` (`frozen_v3_0_0`).
- Added `tests/test_visual_servo_and_skills.py`. All 11 test suites + `tests/test_compliance.py` (0 violations) passed.

### 2026-11-30 — v4.0.0 (`frozen_v4_0_0`): RUA Paradigm Upgrade — Calibrated Multi-View Ray Triangulation & Sandboxed Python Cell Runtime
- **Created**:
  - `core/triangulation.py`: Closed-form N-view least-squares 3D ray intersection (`triangulate_rays_world`, `triangulate_pixels_world`) with cheirality, pairwise parallax angle, and RMS ray-skew residual checks (zero monocular depth bias).
  - `core/python_sandbox.py`: AST-validated, restricted-builtins persistent per-episode Python Cell runtime (`PythonCellSandbox`, `RobotCellProxy`), exposing orthogonal `state`, `perception/triangulation`, `atomic motion`, and `closed-loop skill` primitives via `robot`, synced with ephemeral `EpisodeMemory` and wiped completely on `reset()`.
  - `tests/test_triangulation_and_sandbox.py`: Offline unit tests for exact/noisy calibrated triangulation, degenerate ray rejection, sandbox security isolation, cell variable persistence, and reset hygiene.
- **Updated**:
  - `core/visual_servo.py`: `EyeInHandVisualServo.center_over_target` now accepts optional `head_ray_w`, collects wrist rays across servo iterations, and triangulates calibrated multi-view 3D `(x, y, z)` to refine the target plane height online.
  - `core/skill_primitives.py`: Wired `head_ray_w` into `pick_object` wrist servoing and added `active_measure` (active head+wrist calibrated ray triangulation).
  - `core/agent_loop.py`: Exposed `run_python` and `active_measure` in `build_tool_schemas()`, updated `FROZEN_SYSTEM_PROMPT` (100% task-agnostic), and wired `PythonCellSandbox` into `KeyposeAgentLoop` with full per-episode `reset()` hygiene.
- **Verification**: All 12 offline unit test suites + `tests/test_compliance.py` (`0 violations` across 55 task names) passed.

### 2026-11-30 — v5.0.0 (`frozen_v5_0_0`): Pure-Agent RUA Architecture — Dual-Model (`gemini-3.1-pro-preview-customtools` + `gemini-robotics-er-2-preview`) & HexaShell 14 Orthogonal Atomic Tools
- **Dual-Model Specialization (`deploy.py`)**:
  - System 2 RUA coding brain: `gemini-3.1-pro-preview-customtools` (default, overridable via `KEYPOSE_MODEL_NAME`, hard per-episode budget guard `KEYPOSE_MAX_BUDGET_USD=1.0`).
  - 2D embodied pointing specialist: `gemini-robotics-er-2-preview` (`KEYPOSE_POINT_MODEL_NAME`), sharing unified `VLMUsageTracker`.
- **HexaShell 14 Orthogonal Atomic Tools (`core/python_sandbox.py`)**:
  - Motion (4): `goto(..., dry_run=False)`, `gripper`, `home`, `wait`.
  - Perception (5): `look`, `find` (returns live SAM boolean mask), `measure` (single-view or active head+wrist ray triangulation), `to_world`, `to_pixel` (plus `triangulate`, `align_2d`).
  - State & Memory (5): `task`, `state`, `things` (ephemeral scene-memory registry), `image` (raw RGB `np.ndarray`), `camera` (calibrated `K` & live FK `T_cam_to_world`).
- **Decluttered Tool Surface (`core/agent_loop.py`)**:
  - Simplified top-level tool schema from 12 overlapping tools down to 4 clean RUA tools (`run_python`, `observe`, `inspect_demo_test_time`, `finish_episode`) with a concise, 100% task-agnostic System Prompt.
- **Verification**: All 13 offline unit test suites + `tests/test_compliance.py` (`0 violations` across 55 RoboDojo task names) passed.
