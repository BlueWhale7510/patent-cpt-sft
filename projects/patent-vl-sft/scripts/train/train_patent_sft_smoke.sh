#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/root/AI/projects/patent-vl-sft"
CONFIG_FILE="${PROJECT_DIR}/configs/qwen25vl_3b_patent_sft_smoke.yaml" \
  "${PROJECT_DIR}/scripts/train/train_patent_sft_from_cpt.sh"
