#!/usr/bin/env python
"""Compare base and CPT LoRA models with PPL and short generations."""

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
        "--adapter",
        default="/root/AI/projects/patent-vl-cpt/outputs/qwen25vl-3b/patent-cpt-qlora-demo3ep",
    )
    parser.add_argument("--eval-file", default="/root/AI/projects/patent-vl-cpt/datasets/eval/eval.jsonl")
    parser.add_argument("--output-dir", default="/root/AI/projects/patent-vl-cpt/reports")
    parser.add_argument("--max-eval-samples", type=int, default=96)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gen-samples", type=int, default=3)
    parser.add_argument("--gen-prompt-chars", type=int, default=420)
    parser.add_argument("--gen-new-tokens", type=int, default=220)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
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


def load_base_model(model_path: str, load_in_4bit: bool):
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


def evaluate_ppl(model, tokenizer, rows: list[dict], max_length: int) -> dict:
    model.eval()
    total_loss_tokens = 0.0
    total_tokens = 0
    losses: list[float] = []
    started = time.time()

    with torch.inference_mode():
        for row in rows:
            enc = tokenizer(
                row["text"],
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(model.device)
            if input_ids.shape[-1] < 2:
                continue
            labels = input_ids.clone()
            outputs = model(input_ids=input_ids, labels=labels)
            token_count = int(input_ids.numel() - 1)
            loss = float(outputs.loss.detach().cpu())
            total_loss_tokens += loss * token_count
            total_tokens += token_count
            losses.append(loss)

    mean_loss = total_loss_tokens / max(total_tokens, 1)
    return {
        "samples": len(losses),
        "tokens": total_tokens,
        "loss": mean_loss,
        "ppl": math.exp(mean_loss) if mean_loss < 20 else float("inf"),
        "runtime_sec": round(time.time() - started, 2),
    }


def build_prompt(text: str, prompt_chars: int) -> str:
    snippet = text[:prompt_chars].strip()
    return (
        "请延续下面这段专利说明书文本，保持专利写作风格、技术术语和结构化表达：\n\n"
        f"{snippet}\n\n续写："
    )


def generate_samples(model, tokenizer, rows: list[dict], sample_count: int, prompt_chars: int, max_new_tokens: int) -> list[dict]:
    model.eval()
    outputs: list[dict] = []
    with torch.inference_mode():
        for idx, row in enumerate(rows[:sample_count]):
            prompt = build_prompt(row["text"], prompt_chars)
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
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
                    "prompt": prompt,
                    "output": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                }
            )
    return outputs


def write_report(output_dir: Path, results: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "base_vs_cpt_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    base = results["ppl"]["base"]
    cpt = results["ppl"]["cpt"]
    improvement = results["ppl"]["ppl_reduction_percent"]
    lines = [
        "# Patent-CPT Demo Evaluation",
        "",
        "## PPL 对比",
        "",
        "| Model | Loss | PPL | Samples | Tokens | Runtime(s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Base | {base['loss']:.4f} | {base['ppl']:.4f} | {base['samples']} | {base['tokens']} | {base['runtime_sec']} |",
        f"| CPT LoRA | {cpt['loss']:.4f} | {cpt['ppl']:.4f} | {cpt['samples']} | {cpt['tokens']} | {cpt['runtime_sec']} |",
        "",
        f"PPL 下降比例：**{improvement:.2f}%**",
        "",
        "## 生成对比",
        "",
    ]
    for item in results["generations"]:
        lines.extend(
            [
                f"### 样例 {item['sample_id']}",
                "",
                "**Prompt**",
                "",
                "```text",
                item["prompt"],
                "```",
                "",
                "**Base 输出**",
                "",
                "```text",
                item["base_output"],
                "```",
                "",
                "**CPT 输出**",
                "",
                "```text",
                item["cpt_output"],
                "```",
                "",
            ]
        )
    (output_dir / "base_vs_cpt_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    eval_rows = read_jsonl(Path(args.eval_file), args.max_eval_samples)
    gen_rows = read_jsonl(Path(args.eval_file), args.gen_samples)
    output_dir = Path(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_base_model(args.base_model, args.load_in_4bit)
    base_ppl = evaluate_ppl(base_model, tokenizer, eval_rows, args.max_length)
    base_generations = generate_samples(
        base_model, tokenizer, gen_rows, args.gen_samples, args.gen_prompt_chars, args.gen_new_tokens
    )
    del base_model
    torch.cuda.empty_cache()

    cpt_base = load_base_model(args.base_model, args.load_in_4bit)
    cpt_model = PeftModel.from_pretrained(cpt_base, args.adapter)
    cpt_ppl = evaluate_ppl(cpt_model, tokenizer, eval_rows, args.max_length)
    cpt_generations = generate_samples(
        cpt_model, tokenizer, gen_rows, args.gen_samples, args.gen_prompt_chars, args.gen_new_tokens
    )

    generations = []
    for base_item, cpt_item in zip(base_generations, cpt_generations):
        generations.append(
            {
                "sample_id": base_item["sample_id"],
                "prompt": base_item["prompt"],
                "base_output": base_item["output"],
                "cpt_output": cpt_item["output"],
            }
        )

    results = {
        "base_model": args.base_model,
        "adapter": args.adapter,
        "eval_file": args.eval_file,
        "ppl": {
            "base": base_ppl,
            "cpt": cpt_ppl,
            "ppl_reduction_percent": (base_ppl["ppl"] - cpt_ppl["ppl"]) / base_ppl["ppl"] * 100,
            "loss_reduction_percent": (base_ppl["loss"] - cpt_ppl["loss"]) / base_ppl["loss"] * 100,
        },
        "generations": generations,
    }
    write_report(output_dir, results)
    print(json.dumps(results["ppl"], ensure_ascii=False, indent=2))
    print(f"Report saved to {output_dir / 'base_vs_cpt_report.md'}")


if __name__ == "__main__":
    main()
