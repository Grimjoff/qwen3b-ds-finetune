"""Unified QLoRA training (P2.2): one YAML config -> adapter + merged 16-bit model + run record.

    python train.py configs/sft-mix-raw-q3b-s42.yaml [--eval] [--set train.epochs=3 ...]

Outputs: `runs/<run_name>/` (config.yaml = resolved config, meta.json = git commit/versions/data counts,
loss_log.json, label_check.json), `adapters/<run_name>/` (LoRA adapter), `models/<run_name>/` (merged 16-bit).
Replaces `train_aligned.py` / `train_baseline.py` (kept until R1 is accepted, then moved to archive/).
GPU only for the actual run; `--dry_run` builds the data and writes the config on CPU.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

from modelquant.train_config import load_config, run_paths
from modelquant.train_data import build_texts, build_val_texts


def parse_overrides(pairs: list[str]) -> dict:
    """['train.epochs=3', 'data.fold=B'] -> nested dict (values parsed as YAML)."""
    out: dict = {}
    for p in pairs or []:
        key, _, val = p.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {p!r}")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_run_record(cfg: dict, counts: dict, run_dir: Path, n_val: int = 0) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    meta = {"git_commit": git_commit(), "data_counts": counts, "total_rows": sum(v for k, v in counts.items() if not k.startswith("_")),
            "validation_rows": n_val}
    try:
        import importlib.metadata as md
        meta["versions"] = {p: md.version(p) for p in ("torch", "transformers", "trl", "peft", "unsloth", "datasets")}
    except Exception:
        pass
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML run config (see configs/)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override config values, e.g. train.epochs=3")
    ap.add_argument("--dry_run", action="store_true", help="build data + write runs/<name>/ only (CPU, no training)")
    ap.add_argument("--eval", action="store_true",
                    help="after merging: DS-1000 fold-B eval and general-coding generation (GPU, sequential)")
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    paths = run_paths(cfg)
    texts, counts = build_texts(cfg["data"], cfg["seed"])
    val_texts = build_val_texts(cfg["data"])
    print(f"Run {cfg['run_name']}: {len(texts)} training rows {counts}, {len(val_texts)} validation rows")
    write_run_record(cfg, counts, paths["run_dir"], len(val_texts))
    if args.dry_run:
        print(f"Dry run: record written to {paths['run_dir']}")
        return

    # Heavy imports only now (unsloth must be imported before transformers/trl).
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    import gc
    import shutil
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer

    t, lo = cfg["train"], cfg["lora"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"], max_seq_length=cfg["max_seq_length"], load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=lo["r"], target_modules=lo["target_modules"], lora_alpha=lo["alpha"],
        lora_dropout=lo["dropout"], bias="none", use_gradient_checkpointing="unsloth", random_state=cfg["seed"])

    adapter_tmp = paths["model"].with_name(paths["model"].name + "_adapter")
    adapter_tmp.mkdir(parents=True, exist_ok=True)
    # P2.8: with validation on, log eval_loss `evals_per_epoch` times per epoch and keep one adapter per epoch
    # (checkpoint-<step> under <adapter_tmp>/); the per-epoch val pass@1 is run afterwards by scripts/val_curve.py.
    eval_kw = {"save_strategy": "no"}
    if val_texts:
        steps_per_epoch = math.ceil(len(texts) / (t["batch_size"] * t["grad_accum"]))
        eval_kw = dict(eval_strategy="steps", eval_steps=max(1, steps_per_epoch // t["evals_per_epoch"]),
                       per_device_eval_batch_size=t["batch_size"], save_strategy="epoch", save_total_limit=None)
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=Dataset.from_dict({"text": texts}),
        eval_dataset=Dataset.from_dict({"text": val_texts}) if val_texts else None,
        dataset_text_field="text", max_seq_length=cfg["max_seq_length"], dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=t["batch_size"], gradient_accumulation_steps=t["grad_accum"],
            warmup_steps=t["warmup_steps"], num_train_epochs=t["epochs"], learning_rate=t["lr"],
            lr_scheduler_type=t["scheduler"], weight_decay=t["weight_decay"], bf16=True,
            logging_steps=t["logging_steps"], optim="adamw_8bit", output_dir=str(adapter_tmp), seed=cfg["seed"], **eval_kw))
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
    # P2.8 one-time check: labels are -100 on all system/user tokens and the assistant header, real on the
    # assistant tokens incl. <|im_end|>. Fails before any training step if the mask is wrong.
    from modelquant.label_check import check_dataset_masks
    label_report = check_dataset_masks(trainer.train_dataset, tokenizer, n=8)
    (paths["run_dir"] / "label_check.json").write_text(json.dumps(label_report, indent=2), encoding="utf-8")
    print(f"Label mask OK on {label_report['checked']} rows ({label_report['supervised_tokens']}/"
          f"{label_report['total_tokens']} tokens supervised). Example supervised text:"
          "\n" + label_report["example_supervised_text"][:300])
    trainer.train()
    (paths["run_dir"] / "loss_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")

    model.save_pretrained(str(adapter_tmp))
    tokenizer.save_pretrained(str(adapter_tmp))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    merge_model, merge_tok = FastLanguageModel.from_pretrained(
        model_name=str(adapter_tmp), max_seq_length=cfg["max_seq_length"], load_in_4bit=True)
    merge_model.save_pretrained_merged(str(paths["model"]), merge_tok, save_method="merged_16bit")
    del merge_model
    gc.collect()
    torch.cuda.empty_cache()

    paths["adapter"].parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(paths["adapter"], ignore_errors=True)
    shutil.move(str(adapter_tmp), str(paths["adapter"]))
    print(f"Adapter: {paths['adapter']}  Merged model: {paths['model']}")

    if args.eval:
        name = cfg["run_name"]
        for cmd in ([sys.executable, "eval_ds1000.py", "--model", str(paths["model"]), "--tag", name],
                    [sys.executable, "eval_general.py", "--model", str(paths["model"]), "--tag", name]):
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        print("General samples written; score them with scripts/score_general_docker.ps1 (see TASKS.md P1.4).")


if __name__ == "__main__":
    main()
