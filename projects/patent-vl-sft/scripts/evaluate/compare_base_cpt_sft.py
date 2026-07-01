#!/usr/bin/env python
"""Compare base, CPT adapter, and SFT adapter on patent SFT test data."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="/root/AI/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument(
        "--cpt-adapter",
        default="/root/AI/projects/patent-vl-cpt/outputs/qwen25vl-3b/patent-cpt-qlora-demo3ep",
    )
    parser.add_argument(
        "--sft-adapter",
        default="/root/AI/projects/patent-vl-sft/outputs/qwen25vl-3b/patent-sft-from-cpt-qlora-demo",
    )
    parser.add_argument("--test-file", default="/root/AI/projects/patent-vl-sft/datasets/test.jsonl")
    parser.add_argument("--output-dir", default="/root/AI/projects/patent-vl-sft/reports")
    parser.add_argument("--max-eval-samples", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gen-samples", type=int, default=5)
    parser.add_argument("--gen-new-tokens", type=int, default=360)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_user_prompt(row: dict) -> str:
    instruction = str(row.get("instruction", "")).strip()
    user_input = str(row.get("input", "")).strip()
    if user_input:
        return f"{instruction}\n\n{user_input}"
    return instruction


def apply_prompt_template(tokenizer, row: dict) -> str:
    messages = [{"role": "user", "content": build_user_prompt(row)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def apply_full_template(tokenizer, row: dict) -> str:
    messages = [
        {"role": "user", "content": build_user_prompt(row)},
        {"role": "assistant", "content": str(row.get("output", "")).strip()},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def load_model(model_path: str, load_in_4bit: bool):
    quant_config = None
    if load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return AutoModelForImageTextToText.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quant_config,
    )


def evaluate_response_ppl(model, tokenizer, rows: list[dict], max_length: int) -> dict:
    model.eval()
    total_loss_tokens = 0.0
    total_tokens = 0
    used_samples = 0
    started = time.time()

    with torch.inference_mode():
        for row in rows:
            prompt_text = apply_prompt_template(tokenizer, row)
            full_text = apply_full_template(tokenizer, row)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            enc = tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(model.device)
            if input_ids.shape[-1] < 2:
                continue

            labels = input_ids.clone()
            prompt_len = min(len(prompt_ids), labels.shape[-1])
            labels[:, :prompt_len] = -100
            token_count = int((labels != -100).sum().item())
            if token_count < 1:
                continue

            outputs = model(input_ids=input_ids, labels=labels)
            loss = float(outputs.loss.detach().cpu())
            total_loss_tokens += loss * token_count
            total_tokens += token_count
            used_samples += 1

    mean_loss = total_loss_tokens / max(total_tokens, 1)
    return {
        "samples": used_samples,
        "tokens": total_tokens,
        "loss": mean_loss,
        "ppl": math.exp(mean_loss) if mean_loss < 20 else float("inf"),
        "runtime_sec": round(time.time() - started, 2),
    }


def generate_samples(model, tokenizer, rows: list[dict], sample_count: int, max_new_tokens: int) -> list[dict]:
    model.eval()
    outputs: list[dict] = []
    with torch.inference_mode():
        for idx, row in enumerate(rows[:sample_count]):
            prompt_text = apply_prompt_template(tokenizer, row)
            enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=1536, add_special_tokens=False)
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(model.device)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = generated[0, input_ids.shape[-1] :]
            outputs.append(
                {
                    "sample_id": idx,
                    "task_type": row.get("task_type", ""),
                    "instruction": row.get("instruction", ""),
                    "input": row.get("input", ""),
                    "reference": row.get("output", ""),
                    "output": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                }
            )
    return outputs


def eval_one(name: str, args: argparse.Namespace, tokenizer, rows: list[dict], gen_rows: list[dict]) -> dict:
    if name == "base":
        model = load_model(args.base_model, args.load_in_4bit)
    elif name == "cpt":
        model = PeftModel.from_pretrained(load_model(args.base_model, args.load_in_4bit), args.cpt_adapter)
    elif name == "sft":
        model = PeftModel.from_pretrained(load_model(args.base_model, args.load_in_4bit), args.sft_adapter)
    else:
        raise ValueError(name)

    ppl = evaluate_response_ppl(model, tokenizer, rows, args.max_length)
    generations = generate_samples(model, tokenizer, gen_rows, args.gen_samples, args.gen_new_tokens)
    del model
    torch.cuda.empty_cache()
    return {"ppl": ppl, "generations": generations}


def write_report(output_dir: Path, results: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "base_cpt_sft_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = results["metrics"]
    lines = [
        "# Patent-SFT Base/CPT/SFT Evaluation",
        "",
        "## Response-only PPL",
        "",
        "| Model | Loss | PPL | Samples | Tokens | Runtime(s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["base", "cpt", "sft"]:
        item = rows[name]
        lines.append(
            f"| {name.upper()} | {item['loss']:.4f} | {item['ppl']:.4f} | "
            f"{item['samples']} | {item['tokens']} | {item['runtime_sec']} |"
        )

    base_ppl = rows["base"]["ppl"]
    sft_ppl = rows["sft"]["ppl"]
    cpt_ppl = rows["cpt"]["ppl"]
    lines.extend(
        [
            "",
            f"SFT vs Base PPL change: **{(base_ppl - sft_ppl) / base_ppl * 100:.2f}%**",
            f"SFT vs CPT PPL change: **{(cpt_ppl - sft_ppl) / cpt_ppl * 100:.2f}%**",
            "",
            "## Generation Samples",
            "",
        ]
    )

    for idx in range(len(results["generations"]["sft"])):
        base_item = results["generations"]["base"][idx]
        cpt_item = results["generations"]["cpt"][idx]
        sft_item = results["generations"]["sft"][idx]
        lines.extend(
            [
                f"### Sample {idx} - {sft_item['task_type']}",
                "",
                "**Instruction**",
                "",
                "```text",
                sft_item["instruction"],
                "",
                sft_item["input"],
                "```",
                "",
                "**Reference**",
                "",
                "```text",
                sft_item["reference"],
                "```",
                "",
                "**Base Output**",
                "",
                "```text",
                base_item["output"],
                "```",
                "",
                "**CPT Output**",
                "",
                "```text",
                cpt_item["output"],
                "```",
                "",
                "**SFT Output**",
                "",
                "```text",
                sft_item["output"],
                "```",
                "",
            ]
        )

    (output_dir / "base_cpt_sft_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    test_rows = read_jsonl(Path(args.test_file), args.max_eval_samples)
    gen_rows = read_jsonl(Path(args.test_file), args.gen_samples)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    outputs = {}
    for name in ["base", "cpt", "sft"]:
        outputs[name] = eval_one(name, args, tokenizer, test_rows, gen_rows)

    results = {
        "base_model": args.base_model,
        "cpt_adapter": args.cpt_adapter,
        "sft_adapter": args.sft_adapter,
        "test_file": args.test_file,
        "metrics": {name: outputs[name]["ppl"] for name in outputs},
        "generations": {name: outputs[name]["generations"] for name in outputs},
    }
    write_report(Path(args.output_dir), results)
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2))
    print(f"Report saved to {Path(args.output_dir) / 'base_cpt_sft_report.md'}")


if __name__ == "__main__":
    main()
