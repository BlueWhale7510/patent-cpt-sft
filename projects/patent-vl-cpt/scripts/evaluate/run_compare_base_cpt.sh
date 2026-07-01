#!/usr/bin/env bash
set -euo pipefail

ENV_PY="${ENV_PY:-/root/miniconda3/envs/patent-vl/bin/python}"
PROJECT_DIR="/root/AI/projects/patent-vl-cpt"
ADAPTER="${ADAPTER:-${PROJECT_DIR}/outputs/qwen25vl-3b/patent-cpt-qlora-demo3ep}"

export PYTHONPATH="${PROJECT_DIR}/scripts/compat_py310:${PROJECT_DIR}/LlamaFactory/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"${ENV_PY}" "${PROJECT_DIR}/scripts/evaluate/compare_base_cpt.py" \
  --base-model /root/AI/models/Qwen2.5-VL-3B-Instruct \
  --adapter "${ADAPTER}" \
  --eval-file "${PROJECT_DIR}/datasets/eval/eval.jsonl" \
  --output-dir "${PROJECT_DIR}/reports" \
  --max-eval-samples 96 \
  --gen-samples 3 \
  --gen-new-tokens 220
