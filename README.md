# ModelQuant

Fine-tuning Qwen2.5-3B-Instruct (QLoRA) on DS-1000 data-science problems, evaluated on a frozen,
family-grouped, leak-free 2-fold split; quantization of the best model is the end goal.
This README is a placeholder until the write-up (TASKS.md P4.1). Current status: `TASKS.md`,
findings: `FINDINGS.md`, results: `BENCHMARK.md` and `eval_results/general/GENERAL.md`.

## Layout

```
modelquant/            library code (imported by the scripts below)
  ds1000_common.py     prompts, targets, extraction: single source of truth for train AND eval
  splits.py            frozen family-grouped DS-1000 folds (python -m modelquant.splits)
  stats.py             Wilson CI, McNemar, paired bootstrap, protocol key
eval_ds1000.py         DS-1000 accuracy / latency eval, BENCHMARK.md report
eval_general.py        HumanEval+/MBPP+ regression check (evalplus)
train_aligned.py       QLoRA SFT on DS-1000 fold A + generic data -> models/Instruct_Aligned
train_baseline.py      QLoRA SFT on generic data only -> models/Instruct_Baseline
prepare_data.py        builds processed_ml_dataset/ (generic training data)
inference.py           interactive demo
scripts/               one-off tools (check_references.py: harness validation on reference solutions)
tests/                 pytest suite (run from the repo root: python -m pytest)
splits/                frozen split files (never regenerate)
eval_results/          result JSONs, reference_check.json, general/ (HumanEval+/MBPP+)
archive/               deprecated code kept for history (not maintained)
models/                weights, gitignored (current models, legacy/, checkpoints/)
```

## Environments
- `.venv`: training + generation (Unsloth, torch). `py -3.11 -m venv .venv` and
  `.venv\Scripts\python -m pip install -r requirements-train.txt` (full freeze in `requirements-train.lock.txt`).
- `.venv-exec`: DS-1000 test execution, pinned to the official library versions
  (`py -3.10 -m venv .venv-exec` and `.venv-exec\Scripts\python -m pip install -r requirements-exec.txt`).
