#!/usr/bin/env python
"""Validate Patent-VL-SFT files and Python dependencies before GPU training."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path


PROJECT_DIR = Path("/root/AI/projects/patent-vl-sft")
CPT_PROJECT_DIR = Path("/root/AI/projects/patent-vl-cpt")
PY310_COMPAT_DIR = CPT_PROJECT_DIR / "scripts" / "compat_py310"
LLAMAFACTORY_SRC = CPT_PROJECT_DIR / "LlamaFactory" / "src"
BASE_MODEL_DIR = Path("/root/AI/models/Qwen2.5-VL-3B-Instruct")
CPT_ADAPTER_DIR = CPT_PROJECT_DIR / "outputs" / "qwen25vl-3b" / "patent-cpt-qlora-demo3ep"
DATASET_DIR = PROJECT_DIR / "datasets"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "qwen25vl_3b_patent_sft_from_cpt_qlora_demo.yaml"


if PY310_COMPAT_DIR.exists() and str(PY310_COMPAT_DIR) not in sys.path:
    sys.path.insert(0, str(PY310_COMPAT_DIR))

for thread_env_name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    try:
        thread_count = int(os.environ.get(thread_env_name, "4"))
    except ValueError:
        thread_count = 4
    if thread_count <= 0:
        os.environ[thread_env_name] = "4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG))
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA is not visible.")
    parser.add_argument("--check-quant-deps", action="store_true", help="Also check optional GPTQ/AWQ export deps.")
    return parser.parse_args()


def check(condition: bool, ok: str, fail: str, errors: list[str]) -> None:
    if condition:
        print(f"[OK] {ok}")
    else:
        print(f"[FAIL] {fail}")
        errors.append(fail)


def warn(condition: bool, ok: str, message: str) -> None:
    if condition:
        print(f"[OK] {ok}")
    else:
        print(f"[WARN] {message}")


def module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "installed"))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def validate_jsonl(path: Path, required: set[str], errors: list[str]) -> None:
    rows = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                item = json.loads(line)
            except Exception as exc:
                errors.append(f"{path}:{line_no} invalid JSON: {exc}")
                continue
            missing = required - set(item)
            if missing:
                errors.append(f"{path}:{line_no} missing fields: {sorted(missing)}")
    if rows == 0:
        errors.append(f"{path} is empty")


def main() -> int:
    args = parse_args()
    config_file = Path(args.config_file)
    errors: list[str] = []

    check(
        sys.version_info >= (3, 11) or (PY310_COMPAT_DIR.exists() and str(PY310_COMPAT_DIR) in sys.path),
        f"Python version is {sys.version.split()[0]} with project compatibility path",
        f"Python >= 3.11 or project compat path required, got {sys.version.split()[0]}",
        errors,
    )
    check(BASE_MODEL_DIR.exists(), f"Base model exists: {BASE_MODEL_DIR}", f"Missing base model: {BASE_MODEL_DIR}", errors)
    check(
        (CPT_ADAPTER_DIR / "adapter_model.safetensors").exists(),
        f"CPT adapter exists: {CPT_ADAPTER_DIR}",
        f"Missing CPT adapter: {CPT_ADAPTER_DIR}",
        errors,
    )
    check(config_file.exists(), f"Training config exists: {config_file}", f"Missing config: {config_file}", errors)

    dataset_info = DATASET_DIR / "dataset_info.json"
    try:
        info = json.loads(dataset_info.read_text(encoding="utf-8"))
    except Exception:
        info = {}
    check(
        {"patent_sft_train", "patent_sft_eval", "patent_sft_test"}.issubset(info),
        f"Dataset registry exists: {dataset_info}",
        f"Dataset registry missing required SFT entries: {dataset_info}",
        errors,
    )

    required_fields = {"instruction", "input", "output"}
    for split, expected_min in [("train", 1), ("val", 1), ("test", 1)]:
        path = DATASET_DIR / f"{split}.jsonl"
        rows = count_jsonl(path)
        check(rows >= expected_min, f"{split}.jsonl has {rows} rows", f"Missing or empty dataset: {path}", errors)
        if rows:
            validate_jsonl(path, required_fields, errors)

    for name in ["torch", "transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes"]:
        version = module_version(name)
        check(version is not None, f"{name} {version}", f"Missing Python package: {name}", errors)

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if cuda_ok else 0
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok and gpu_count else "none"
    except Exception:
        cuda_ok = False
        gpu_count = 0
        gpu_name = "none"

    if args.require_cuda:
        check(cuda_ok, f"CUDA visible: {gpu_count} GPU(s), first GPU: {gpu_name}", "CUDA is not visible.", errors)
    else:
        warn(cuda_ok, f"CUDA visible: {gpu_count} GPU(s), first GPU: {gpu_name}", "CUDA is not visible; OK for no-card checks, not OK for training.")

    if str(LLAMAFACTORY_SRC) not in sys.path:
        sys.path.insert(0, str(LLAMAFACTORY_SRC))
    try:
        import llamafactory  # noqa: F401

        check(True, f"LlamaFactory import works from {LLAMAFACTORY_SRC}", "", errors)
    except Exception as exc:
        check(False, "", f"LlamaFactory import failed: {exc}", errors)

    if args.check_quant_deps:
        for name in ["optimum", "gptqmodel"]:
            version = module_version(name)
            check(version is not None, f"{name} {version}", f"Missing optional GPTQ export package: {name}", errors)
        awq_version = module_version("awq")
        warn(awq_version is not None, f"autoawq {awq_version}", "autoawq is missing; AWQ export is not available in this env.")

    if errors:
        print("\nEnvironment check failed.")
        for item in errors[:20]:
            print(f"- {item}")
        if len(errors) > 20:
            print(f"- ... {len(errors) - 20} more")
        return 1

    print("\nPatent-VL-SFT environment/files look ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
