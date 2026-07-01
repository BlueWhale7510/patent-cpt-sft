#!/usr/bin/env python
"""Validate the local environment before launching Patent-CPT training."""

from __future__ import annotations

import importlib
import json
import argparse
import sys
import os
from pathlib import Path


PROJECT_DIR = Path("/root/AI/projects/patent-vl-cpt")
PY310_COMPAT_DIR = PROJECT_DIR / "scripts" / "compat_py310"
LLAMAFACTORY_SRC = PROJECT_DIR / "LlamaFactory" / "src"
MODEL_DIR = Path("/root/AI/models/Qwen2.5-VL-3B-Instruct")
DATASET_DIR = PROJECT_DIR / "datasets"
CONFIG_FILE = PROJECT_DIR / "configs" / "qwen25vl_3b_patent_cpt_qlora.yaml"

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
    parser.add_argument(
        "--config-file",
        default=str(CONFIG_FILE),
        help="Training YAML to validate before launching LlamaFactory.",
    )
    return parser.parse_args()


def check(condition: bool, ok: str, fail: str, errors: list[str]) -> None:
    if condition:
        print(f"[OK] {ok}")
    else:
        print(f"[FAIL] {fail}")
        errors.append(fail)


def module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "installed"))


def import_version(name: str) -> tuple[int, ...] | None:
    version = module_version(name)
    if version is None:
        return None
    parts: list[int] = []
    for piece in version.replace("-", ".").split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    args = parse_args()
    config_file = Path(args.config_file)
    errors: list[str] = []

    py310_compat = PY310_COMPAT_DIR.exists() and str(PY310_COMPAT_DIR) in sys.path
    check(
        sys.version_info >= (3, 11) or py310_compat,
        f"Python version is {sys.version.split()[0]} with project compatibility path",
        f"Python >= 3.11 or project compat path required, got {sys.version.split()[0]}",
        errors,
    )

    check(MODEL_DIR.exists(), f"Model directory exists: {MODEL_DIR}", f"Missing model directory: {MODEL_DIR}", errors)
    check(config_file.exists(), f"Training config exists: {config_file}", f"Missing config file: {config_file}", errors)

    for split in ["train", "eval", "test"]:
        path = DATASET_DIR / split / f"{split}.jsonl"
        rows = count_jsonl(path)
        check(rows > 0, f"{split}.jsonl has {rows} rows", f"Missing or empty dataset file: {path}", errors)

    dataset_info = DATASET_DIR / "dataset_info.json"
    try:
        info = json.loads(dataset_info.read_text(encoding="utf-8"))
    except Exception:
        info = {}
    check(
        {"patent_cpt_train", "patent_cpt_eval"}.issubset(info),
        f"Dataset registry exists: {dataset_info}",
        f"Dataset registry is missing patent_cpt_train/patent_cpt_eval: {dataset_info}",
        errors,
    )

    for name in ["torch", "transformers", "datasets", "accelerate", "peft", "trl"]:
        version = module_version(name)
        check(version is not None, f"{name} {version}", f"Missing Python package: {name}", errors)

    bounds = {
        "transformers": ((4, 55, 0), (5, 6, 0)),
        "datasets": ((2, 16, 0), (4, 0, 0)),
        "accelerate": ((1, 3, 0), (1, 11, 0)),
        "peft": ((0, 18, 0), (0, 18, 1)),
        "trl": ((0, 18, 0), (0, 24, 0)),
    }
    for name, (low, high) in bounds.items():
        version_tuple = import_version(name)
        check(
            version_tuple is not None and low <= version_tuple <= high,
            f"{name} is within LlamaFactory supported range",
            f"{name} is outside LlamaFactory supported range: installed {module_version(name)}, expected >= {'.'.join(map(str, low))}, <= {'.'.join(map(str, high))}",
            errors,
        )

    bnb_version = module_version("bitsandbytes")
    check(
        bnb_version is not None,
        f"bitsandbytes {bnb_version}",
        "Missing bitsandbytes; required for quantization_bit: 4 QLoRA.",
        errors,
    )

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if cuda_ok else 0
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok and gpu_count else "none"
    except Exception:
        cuda_ok = False
        gpu_count = 0
        gpu_name = "none"
    check(cuda_ok, f"CUDA visible: {gpu_count} GPU(s), first GPU: {gpu_name}", "CUDA is not visible to PyTorch.", errors)

    if str(LLAMAFACTORY_SRC) not in sys.path:
        sys.path.insert(0, str(LLAMAFACTORY_SRC))
    try:
        import llamafactory  # noqa: F401

        check(True, f"LlamaFactory import works from {LLAMAFACTORY_SRC}", "", errors)
    except Exception as exc:
        check(False, "", f"LlamaFactory import failed: {exc}", errors)

    if errors:
        print("\nEnvironment is not ready for training. Fix the [FAIL] items above and run this check again.")
        return 1

    print("\nEnvironment looks ready for Patent-CPT training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
