# Patent-VL-SFT

This project fine-tunes `/root/AI/models/Qwen2.5-VL-3B-Instruct` on mock patent SFT data, starting from the CPT LoRA adapter produced by `patent-vl-cpt`.

## Current Data

- Train: `/root/AI/projects/patent-vl-sft/datasets/train.jsonl` - 240 rows
- Eval: `/root/AI/projects/patent-vl-sft/datasets/val.jsonl` - 30 rows
- Test: `/root/AI/projects/patent-vl-sft/datasets/test.jsonl` - 30 rows
- Format: Alpaca JSONL with `instruction`, `input`, `output`

## No-GPU Checks

```bash
/root/miniconda3/envs/patent-vl/bin/python /root/AI/projects/patent-vl-sft/scripts/train/check_sft_env.py
```

This validates data, configs, Python dependencies, base model path, CPT adapter path, and LlamaFactory import. CUDA is allowed to be unavailable in this check.

## GPU Smoke Test

Run this after enabling GPU:

```bash
/root/AI/projects/patent-vl-sft/scripts/train/train_patent_sft_smoke.sh
```

The smoke config runs only 3 training steps on 12 samples.

## Demo SFT Training

```bash
/root/AI/projects/patent-vl-sft/scripts/train/train_patent_sft_from_cpt.sh
```

Multi-GPU example:

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=2 /root/AI/projects/patent-vl-sft/scripts/train/train_patent_sft_from_cpt.sh
```

Output adapter:

```text
/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-qlora-demo
```

## Evaluation

After SFT training:

```bash
/root/AI/projects/patent-vl-sft/scripts/evaluate/run_compare_base_cpt_sft.sh
```

This compares Base, CPT adapter, and SFT adapter on response-only test PPL and generation samples.

Reports:

```text
/root/AI/projects/patent-vl-sft/reports/base_cpt_sft_report.md
/root/AI/projects/patent-vl-sft/reports/base_cpt_sft_results.json
```

## Merge

After SFT training:

```bash
/root/AI/projects/patent-vl-sft/scripts/export/merge_sft_lora.sh
```

Merged model output:

```text
/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-merged
```

## GPTQ Int4 Export

GPTQ export requires extra packages that are not currently installed in the `patent-vl` env:

```bash
pip install "optimum>=1.24.0" "gptqmodel>=2.0.0"
```

Then run:

```bash
/root/AI/projects/patent-vl-sft/scripts/export/export_gptq_int4.sh
```

Quantized model output:

```text
/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-gptq-int4
```

## AWQ Int4 Export

AWQ export requires `autoawq` and depends on whether AutoAWQ supports the merged Qwen2.5-VL architecture in the installed version.

```bash
pip install "autoawq"
/root/AI/projects/patent-vl-sft/scripts/export/export_awq_int4.sh
```

AWQ output:

```text
/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-awq-int4
```
