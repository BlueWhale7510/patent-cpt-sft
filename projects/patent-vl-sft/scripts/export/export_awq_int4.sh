#!/usr/bin/env bash
set -euo pipefail

ENV_PY="${ENV_PY:-/root/miniconda3/envs/patent-vl/bin/python}"
PROJECT_DIR="/root/AI/projects/patent-vl-sft"
CPT_PROJECT_DIR="/root/AI/projects/patent-vl-cpt"

export PYTHONPATH="${CPT_PROJECT_DIR}/scripts/compat_py310:${CPT_PROJECT_DIR}/LlamaFactory/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"${ENV_PY}" "${PROJECT_DIR}/scripts/export/export_awq_int4.py"
