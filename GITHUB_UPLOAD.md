# GitHub Upload Guide

## Quantization Status

Current status:

- CPT training: done.
- SFT training: done.
- Base/CPT/SFT evaluation: done.
- SFT LoRA merge: done.
- GPTQ/AWQ int4 quantization: not run yet.

Quantization scripts are prepared under:

```text
/root/AI/projects/patent-vl-sft/scripts/export/export_gptq_int4.sh
/root/AI/projects/patent-vl-sft/scripts/export/export_awq_int4.sh
```

GPTQ requires:

```bash
pip install "optimum>=1.24.0" "gptqmodel>=2.0.0"
```

AWQ requires:

```bash
pip install "autoawq"
```

## Recommended Git Strategy

Do not upload local model weights, training checkpoints, optimizer states, conda environments, raw patent data, or secrets.

The following ignore files have been added:

```text
/root/AI/.gitignore
/root/AI/projects/patent-vl-cpt/.gitignore
/root/AI/projects/patent-vl-sft/.gitignore
```

Use `/root/AI` as the repository root if you want both CPT and SFT projects in one GitHub repo.

The local `projects/patent-vl-cpt/LlamaFactory/` checkout is ignored. On a fresh machine, clone LlamaFactory separately into that path or adjust `PYTHONPATH` in the scripts:

```bash
cd /root/AI/projects/patent-vl-cpt
git clone https://github.com/hiyouga/LLaMA-Factory.git LlamaFactory
```

## Check What Would Be Added

```bash
cd /root/AI
git init
git status --short
git add --dry-run .
```

Check for large files before committing:

```bash
find . -type f -size +50M \
  -not -path './.git/*' \
  -not -path './models/*' \
  -not -path './datasets/parsed/*' \
  -not -path '*/outputs/*' \
  -printf '%s %p\n' | sort -nr | head
```

Check for likely secret files:

```bash
find . -type f \( \
  -name '*.pem' -o -name '*.key' -o -name '.env' -o -name '.env.*' -o \
  -iname '*secret*' -o -iname '*credential*' -o -iname '*token*' \
\) -not -path './.git/*'
```

## First Commit

```bash
cd /root/AI
git add .
git status --short
git commit -m "Add patent VL CPT and SFT training pipeline"
```

## Push to GitHub

Create an empty GitHub repository first, then:

```bash
git branch -M main
git remote add origin git@github.com:<your-org-or-user>/<repo-name>.git
git push -u origin main
```

If using HTTPS:

```bash
git remote add origin https://github.com/<your-org-or-user>/<repo-name>.git
git push -u origin main
```

## Optional: Keep Model Weights Elsewhere

Upload model weights and adapters to an internal artifact store, Hugging Face private repo, ModelScope private repo, or object storage. Keep only paths and reproduction scripts in GitHub.
