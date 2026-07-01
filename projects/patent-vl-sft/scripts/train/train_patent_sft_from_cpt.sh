#!/usr/bin/env bash
set -euo pipefail

ENV_PY="${ENV_PY:-/root/miniconda3/envs/patent-vl/bin/python}"
PROJECT_DIR="/root/AI/projects/patent-vl-sft"
CPT_PROJECT_DIR="/root/AI/projects/patent-vl-cpt"
CONFIG_FILE="${CONFIG_FILE:-${PROJECT_DIR}/configs/qwen25vl_3b_patent_sft_from_cpt_qlora_demo.yaml}"

export PYTHONPATH="${CPT_PROJECT_DIR}/scripts/compat_py310:${CPT_PROJECT_DIR}/LlamaFactory/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"${ENV_PY}" "${PROJECT_DIR}/scripts/train/check_sft_env.py" --config-file "${CONFIG_FILE}" --require-cuda

cd "${CPT_PROJECT_DIR}/LlamaFactory"

GPU_COUNT="$("${ENV_PY}" - <<'PY'
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${GPU_COUNT}}"

if [[ "${FORCE_TORCHRUN:-0}" == "1" || "${NPROC_PER_NODE}" -gt 1 ]]; then
  "${ENV_PY}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
    -m llamafactory.cli train "${CONFIG_FILE}"
else
  "${ENV_PY}" -m llamafactory.cli train "${CONFIG_FILE}"
fi
