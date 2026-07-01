#!/usr/bin/env python
"""Export an AWQ int4 model from the merged Patent-SFT model.

This is optional and depends on autoawq support for the merged model architecture.
Run after merge_sft_lora.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-merged",
    )
    parser.add_argument(
        "--output-dir",
        default="/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-awq-int4",
    )
    parser.add_argument("--calib-file", default="/root/AI/projects/patent-vl-sft/datasets/quant_calib.jsonl")
    parser.add_argument("--max-calib-samples", type=int, default=128)
    parser.add_argument("--max-calib-chars", type=int, default=4096)
    parser.add_argument("--w-bit", type=int, default=4)
    parser.add_argument("--q-group-size", type=int, default=128)
    parser.add_argument("--zero-point", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def read_calib(path: Path, limit: int, max_chars: int) -> list[str]:
    rows: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = str(json.loads(line).get("text", "")).strip()
            if text:
                rows.append(text[:max_chars])
            if len(rows) >= limit:
                break
    return rows


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    calib_file = Path(args.calib_file)

    if not model_path.exists():
        raise FileNotFoundError(f"Merged model does not exist: {model_path}")
    if not calib_file.exists():
        raise FileNotFoundError(f"Calibration file does not exist: {calib_file}")

    try:
        from awq import AutoAWQForCausalLM
    except Exception as exc:
        raise RuntimeError('autoawq is required. Install it with: pip install "autoawq"') from exc

    calib_data = read_calib(calib_file, args.max_calib_samples, args.max_calib_chars)
    if not calib_data:
        raise ValueError(f"No calibration rows found in {calib_file}")

    quant_config = {
        "zero_point": args.zero_point,
        "q_group_size": args.q_group_size,
        "w_bit": args.w_bit,
        "version": "GEMM",
    }

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        safetensors=True,
        device_map="auto",
    )
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(output_dir, safetensors=True)
    tokenizer.save_pretrained(output_dir)
    print(f"AWQ int4 model saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
