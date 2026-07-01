#!/usr/bin/env bash
set -euo pipefail

ENV_PY="${ENV_PY:-/root/miniconda3/envs/patent-vl/bin/python}"
PROJECT_DIR="/root/AI/projects/patent-vl-cpt"
export PYTHONPATH="${PROJECT_DIR}/scripts/compat_py310:${PROJECT_DIR}/LlamaFactory/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"${ENV_PY}" "${PROJECT_DIR}/scripts/train/check_training_env.py"

cd "${PROJECT_DIR}/LlamaFactory"
"${ENV_PY}" -m llamafactory.cli train "${PROJECT_DIR}/configs/qwen25vl_3b_patent_cpt_qlora.yaml"
