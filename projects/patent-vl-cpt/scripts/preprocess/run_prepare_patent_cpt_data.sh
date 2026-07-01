#!/usr/bin/env bash
set -euo pipefail

python /root/AI/projects/patent-vl-cpt/scripts/preprocess/prepare_patent_cpt_data.py \
  --input /root/AI/datasets/parsed/patents_sample_1000.jsonl \
  --processed-dir /root/AI/datasets/parsed/processed \
  --project-dataset-dir /root/AI/projects/patent-vl-cpt/datasets \
  --model /root/AI/models/Qwen2.5-VL-3B-Instruct \
  --chunk-size 2048 \
  --overlap 256 \
  --eval-ratio 0.05 \
  --test-ratio 0.05 \
  --seed 42 \
  --overwrite
