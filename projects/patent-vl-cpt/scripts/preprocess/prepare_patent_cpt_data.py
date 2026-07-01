#!/usr/bin/env python
"""Clean, tokenize-chunk, and split patent CPT JSONL data."""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from transformers import AutoTokenizer


INVISIBLE_RE = re.compile(
    "[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)
HTML_TAG_RE = re.compile(r"<[^>\n]{1,80}>")
LONG_REPLACEMENT_RE = re.compile(r"[\ufffd\u25a0\u25a1\u25a3\u25a4\u25a5\u25a6\u25a7\u25a8\u25a9]{3,}")
REPEATED_PUNCT = [
    (re.compile(r"，{2,}"), "，"),
    (re.compile(r"。{2,}"), "。"),
    (re.compile(r"、{2,}"), "、"),
    (re.compile(r"；{2,}"), "；"),
    (re.compile(r"：{2,}"), "："),
    (re.compile(r"！{2,}"), "！"),
    (re.compile(r"？{2,}"), "？"),
    (re.compile(r",{2,}"), ","),
    (re.compile(r"\.{4,}"), "......"),
    (re.compile(r"!{2,}"), "!"),
    (re.compile(r"\?{2,}"), "?"),
    (re.compile(r"…{3,}"), "……"),
]
SECTION_BOUNDARY_RE = re.compile(
    r"\n(?=(摘要|说明书|技术领域|背景技术|发明内容|附图说明|具体实施方式|实施例|权利要求|[0-9]+[.、．]))"
)
SENTENCE_BOUNDARY_CHARS = set("。！？；.!?;")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/root/AI/datasets/parsed/patents_sample_1000.jsonl"),
        help="Raw JSONL file. Each line should contain a text field.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("/root/AI/datasets/parsed/processed"),
        help="Directory for cleaned/chunked JSONL and the processing report.",
    )
    parser.add_argument(
        "--project-dataset-dir",
        type=Path,
        default=Path("/root/AI/projects/patent-vl-cpt/datasets"),
        help="Directory that will receive train/eval/test JSONL files.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/root/AI/models/Qwen2.5-VL-3B-Instruct"),
        help="Tokenizer/model path used for token-level chunking.",
    )
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u3000", " ")
    text = INVISIBLE_RE.sub("", text)
    text = HTML_TAG_RE.sub("", text)
    text = LONG_REPLACEMENT_RE.sub("", text)

    for pattern, replacement in REPEATED_PUNCT:
        text = pattern.sub(replacement, text)

    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * pct
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return values[lower]
    return round(values[lower] + (values[upper] - values[lower]) * (pos - lower))


def find_good_boundary(tokenizer, token_ids: list[int], start: int, hard_end: int, min_end: int) -> int:
    best = hard_end
    search_start = max(min_end, hard_end - 160)
    for pos in range(hard_end, search_start, -1):
        piece = tokenizer.decode(token_ids[pos - 1 : pos], skip_special_tokens=True)
        if piece and piece[-1] in SENTENCE_BOUNDARY_CHARS:
            best = pos
            break

    if best == hard_end:
        window_text = tokenizer.decode(token_ids[search_start:hard_end], skip_special_tokens=True)
        matches = list(SECTION_BOUNDARY_RE.finditer(window_text))
        if matches:
            prefix = window_text[: matches[-1].start()]
            best = search_start + len(tokenizer.encode(prefix, add_special_tokens=False))

    return max(best, min_end, start + 1)


def chunk_token_ids(
    token_ids: list[int],
    tokenizer,
    chunk_size: int,
    overlap: int,
    min_tokens: int,
) -> Iterable[tuple[list[int], int, int]]:
    if len(token_ids) < min_tokens:
        return

    start = 0
    while start < len(token_ids):
        hard_end = min(start + chunk_size, len(token_ids))
        if hard_end == len(token_ids):
            end = hard_end
        else:
            min_end = min(start + max(min_tokens, chunk_size - overlap), hard_end)
            end = find_good_boundary(tokenizer, token_ids, start, hard_end, min_end)

        chunk = token_ids[start:end]
        if len(chunk) >= min_tokens:
            yield chunk, start, end

        if end >= len(token_ids):
            break
        start = max(end - overlap, start + 1)


def write_jsonl(path: Path, rows: Iterable[dict], overwrite: bool) -> int:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def split_patent_ids(patent_ids: list[int], eval_ratio: float, test_ratio: float, seed: int) -> dict[int, str]:
    shuffled = patent_ids[:]
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    test_count = round(total * test_ratio)
    eval_count = round(total * eval_ratio)
    if total >= 20:
        test_count = max(1, test_count)
        eval_count = max(1, eval_count)
    test_ids = set(shuffled[:test_count])
    eval_ids = set(shuffled[test_count : test_count + eval_count])
    return {
        patent_id: "test" if patent_id in test_ids else "eval" if patent_id in eval_ids else "train"
        for patent_id in patent_ids
    }


def build_report(
    args: argparse.Namespace,
    raw_count: int,
    skipped_count: int,
    bad_json_count: int,
    split_counts: Counter,
    chunk_token_lengths: list[int],
    original_token_lengths: list[int],
) -> dict:
    return {
        "input": str(args.input),
        "model": str(args.model),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "min_tokens": args.min_tokens,
        "seed": args.seed,
        "ratios": {
            "train": round(1 - args.eval_ratio - args.test_ratio, 6),
            "eval": args.eval_ratio,
            "test": args.test_ratio,
        },
        "raw_records": raw_count,
        "bad_json_records": bad_json_count,
        "skipped_records": skipped_count,
        "chunk_samples": len(chunk_token_lengths),
        "split_counts": dict(split_counts),
        "original_token_stats": token_stats(original_token_lengths),
        "chunk_token_stats": token_stats(chunk_token_lengths),
    }


def token_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {
            "count": 0,
            "avg": 0,
            "min": 0,
            "max": 0,
            "median": 0,
            "p95": 0,
            "p99": 0,
        }
    ordered = sorted(lengths)
    return {
        "count": len(lengths),
        "avg": round(statistics.mean(lengths), 2),
        "min": ordered[0],
        "max": ordered[-1],
        "median": round(statistics.median(ordered), 2),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
    }


def main() -> None:
    args = parse_args()
    if args.overlap >= args.chunk_size:
        raise ValueError("--overlap must be smaller than --chunk-size.")
    if args.eval_ratio + args.test_ratio >= 1:
        raise ValueError("--eval-ratio + --test-ratio must be < 1.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.project_dataset_dir.mkdir(parents=True, exist_ok=True)

    processed_file = args.processed_dir / f"{args.input.stem}.clean.chunk{args.chunk_size}.jsonl"
    report_file = args.processed_dir / "dataset_report.json"
    project_report_file = args.project_dataset_dir / "dataset_report.json"
    dataset_info_file = args.project_dataset_dir / "dataset_info.json"

    for path in [processed_file, report_file, project_report_file, dataset_info_file]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")

    raw_docs: list[dict] = []
    raw_count = 0
    skipped_count = 0
    bad_json_count = 0
    original_token_lengths: list[int] = []

    with args.input.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw_count += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_json_count += 1
                continue
            text = clean_text(str(row.get("text", "")))
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) < args.min_tokens:
                skipped_count += 1
                continue
            patent_id = len(raw_docs)
            original_token_lengths.append(len(token_ids))
            raw_docs.append({"patent_id": patent_id, "line_no": line_no, "text": text, "token_ids": token_ids})

    split_by_patent = split_patent_ids(
        [doc["patent_id"] for doc in raw_docs],
        eval_ratio=args.eval_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    split_rows: dict[str, list[dict]] = defaultdict(list)
    all_rows: list[dict] = []
    chunk_token_lengths: list[int] = []

    for doc in raw_docs:
        split = split_by_patent[doc["patent_id"]]
        for chunk_index, (chunk_ids, start, end) in enumerate(
            chunk_token_ids(
                doc["token_ids"],
                tokenizer=tokenizer,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                min_tokens=args.min_tokens,
            )
        ):
            text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
            token_count = len(chunk_ids)
            row = {
                "text": text,
                "meta": {
                    "source_file": str(args.input),
                    "source_line": doc["line_no"],
                    "patent_id": doc["patent_id"],
                    "chunk_index": chunk_index,
                    "token_start": start,
                    "token_end": end,
                    "token_count": token_count,
                    "split": split,
                },
            }
            chunk_token_lengths.append(token_count)
            all_rows.append(row)
            split_rows[split].append({"text": text})

    write_jsonl(processed_file, all_rows, overwrite=args.overwrite)
    split_counts = Counter()
    for split in ["train", "eval", "test"]:
        out_file = args.project_dataset_dir / split / f"{split}.jsonl"
        count = write_jsonl(out_file, split_rows[split], overwrite=args.overwrite)
        split_counts[split] = count

    report = build_report(
        args=args,
        raw_count=raw_count,
        skipped_count=skipped_count,
        bad_json_count=bad_json_count,
        split_counts=split_counts,
        chunk_token_lengths=chunk_token_lengths,
        original_token_lengths=original_token_lengths,
    )
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    project_report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dataset_info = {
        "patent_cpt_train": {
            "file_name": "train/train.jsonl",
            "columns": {"prompt": "text"},
        },
        "patent_cpt_eval": {
            "file_name": "eval/eval.jsonl",
            "columns": {"prompt": "text"},
        },
        "patent_cpt_test": {
            "file_name": "test/test.jsonl",
            "columns": {"prompt": "text"},
        },
    }
    dataset_info_file.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
