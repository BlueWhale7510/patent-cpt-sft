#!/usr/bin/env bash
set -euo pipefail

ENV_PY="${ENV_PY:-/root/miniconda3/envs/patent-vl/bin/python}"
PROJECT_DIR="/root/AI/projects/patent-vl-sft"
CPT_PROJECT_DIR="/root/AI/projects/patent-vl-cpt"
SFT_ADAPTER="${SFT_ADAPTER:-${PROJECT_DIR}/outputs/qwen25vl-3b/patent-sft-from-cpt-qlora-demo}"

export PYTHONPATH="${CPT_PROJECT_DIR}/scripts/compat_py310:${CPT_PROJECT_DIR}/LlamaFactory/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"${ENV_PY}" "${PROJECT_DIR}/scripts/evaluate/compare_base_cpt_sft.py" \
  --base-model /root/AI/models/Qwen2.5-VL-3B-Instruct \
  --cpt-adapter "${CPT_PROJECT_DIR}/outputs/qwen25vl-3b/patent-cpt-qlora-demo3ep" \
  --sft-adapter "${SFT_ADAPTER}" \
  --test-file "${PROJECT_DIR}/datasets/test.jsonl" \
  --output-dir "${PROJECT_DIR}/reports" \
  --max-eval-samples 30 \
  --gen-samples 5 \
  --gen-new-tokens 360
