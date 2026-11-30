#!/usr/bin/env bash
set -euo pipefail
bench_name=${1:-RoboDojo}
task_name=${2:-unknown}
ckpt_name=${3:-frozen_v1_5_0}
env_cfg_type=${4:-arx_x5}
action_type=${5:-joint}
seed=${6:-0}
policy_gpu_id=${7:-0}
policy_conda_env=${8:-RoboDojo}
policy_server_port=${9:-18500}
policy_server_host=${10:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${policy_conda_env}" || true
fi

exec env \
  PYTHONWARNINGS=ignore::UserWarning \
  CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
  PYTHONPATH="${XPL_ROOT}:${XPL_ROOT}/..${PYTHONPATH:+:${PYTHONPATH}}" \
  python "${XPL_ROOT}/setup_policy_server.py" \
    --config_path "${yaml_file}" \
    --overrides \
      port="${policy_server_port}" \
      host="${policy_server_host}" \
      bench_name="${bench_name}" \
      task_name="${task_name}" \
      ckpt_name="${ckpt_name}" \
      env_cfg_type="${env_cfg_type}" \
      seed="${seed}" \
      policy_name="${policy_name}" \
      action_type="${action_type}"
