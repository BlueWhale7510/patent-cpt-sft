#!/usr/bin/env python
"""Build a text-only calibration file for GPTQ export from Alpaca SFT JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="/root/AI/projects/patent-vl-sft/datasets/train.jsonl")
    parser.add_argument("--output", default="/root/AI/projects/patent-vl-sft/datasets/quant_calib.jsonl")
    return parser.parse_args()


def build_text(row: dict) -> str:
    instruction = str(row.get("instruction", "")).strip()
    user_input = str(row.get("input", "")).strip()
    output = str(row.get("output", "")).strip()
    return f"{instruction}\n\n{user_input}\n\n{output}".strip()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            text = build_text(row)
            if text:
                fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                written += 1

    print(f"Wrote {written} calibration rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
