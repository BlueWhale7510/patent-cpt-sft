# Patent-CPT

Qwen2.5-VL-3B-Instruct 专利领域 Continued Pretraining demo pipeline.

## 数据处理

从原始专利 JSONL 清洗、按 Qwen tokenizer 切片，并划分 train/eval/test：

```bash
conda run -n patent-vl /root/AI/projects/patent-vl-cpt/scripts/preprocess/run_prepare_patent_cpt_data.sh
```

当前输入：

```text
/root/AI/datasets/parsed/patents_sample_1000.jsonl
```

当前输出：

```text
/root/AI/datasets/parsed/processed/patents_sample_1000.clean.chunk2048.jsonl
/root/AI/datasets/parsed/processed/dataset_report.json
/root/AI/projects/patent-vl-cpt/datasets/train/train.jsonl
/root/AI/projects/patent-vl-cpt/datasets/eval/eval.jsonl
/root/AI/projects/patent-vl-cpt/datasets/test/test.jsonl
/root/AI/projects/patent-vl-cpt/datasets/dataset_info.json
/root/AI/projects/patent-vl-cpt/datasets/dataset_report.json
```

当前样本统计：

```text
raw_records: 1000
chunk_samples: 4141
train: 3726
eval: 210
test: 205
chunk avg tokens: 1811.98
chunk median tokens: 2002
chunk p95 tokens: 2048
chunk p99 tokens: 2048
```

划分按原始专利粒度完成，同一篇专利的 chunk 不会同时进入不同 split。

## 训练

训练配置：

```text
/root/AI/projects/patent-vl-cpt/configs/qwen25vl_3b_patent_cpt_qlora.yaml
```

启动命令：

```bash
/root/AI/projects/patent-vl-cpt/scripts/train/train_patent_cpt_qlora.sh
```

训练脚本会先运行环境检查：

```bash
/root/miniconda3/envs/patent-vl/bin/python /root/AI/projects/patent-vl-cpt/scripts/train/check_training_env.py
```

当前检查到的阻塞项：

```text
Python >= 3.11 required by this LlamaFactory checkout, current patent-vl is Python 3.10.20
bitsandbytes missing, required for quantization_bit: 4 QLoRA
CUDA is not visible to PyTorch in the current session
```

建议先修复 `patent-vl` 或新建 Python 3.11+ 训练环境，并安装 LlamaFactory 依赖与 bitsandbytes。修复后再次运行环境检查，全部 `[OK]` 后即可启动训练。
