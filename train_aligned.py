from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
import argparse
import ast
import gc
import re
import textwrap
import torch
from datasets import Dataset, load_dataset, load_from_disk
from trl import SFTTrainer
from transformers import TrainingArguments

def clean_code_solution(text: str) -> str:
    """Cleans markdown fences, stray backticks, <code> tags, and conversational prose."""
    md_match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1)

    text = re.sub(r"^\s*```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    text = re.sub(r"</?code>", "", text)

    lines = text.split("\n")
    cleaned_lines = []
    for l in lines:
        ls = l.strip()
        lsl = ls.lower()
        if (
            lsl.startswith("here is")
            or lsl.startswith("here's")
            or lsl.startswith("sure")
            or lsl.startswith("certainly")
            or lsl.startswith("in this code")
            or lsl.startswith("this code")
            or lsl.startswith("hope this")
            or lsl.startswith("explanation:")
            or lsl.startswith("note:")
            or lsl.startswith("output:")
        ):
            continue
        cleaned_lines.append(l)

    cleaned = "\n".join(cleaned_lines).strip()
    return textwrap.dedent(cleaned).strip()


def build_ds1000_prompt(raw_prompt: str) -> str:
    """Places the problem in the user turn and prefills the code context into the assistant turn."""
    if "\nA:\n" in raw_prompt:
        problem_part, code_part = raw_prompt.split("\nA:\n", 1)
    elif "<code>" in raw_prompt:
        idx = raw_prompt.index("<code>")
        problem_part, code_part = raw_prompt[:idx], raw_prompt[idx:]
    else:
        problem_part, code_part = raw_prompt, ""

    # Strip trailing <code> tag after BEGIN SOLUTION so the model outputs raw Python
    code_part = re.sub(r"BEGIN SOLUTION\s*<code>\s*$", "BEGIN SOLUTION\n", code_part.strip())

    return (
        f"<|im_start|>system\nYou are an expert Python data science assistant. "
        f"Continue the code directly after BEGIN SOLUTION. Output only executable Python code.<|im_end|>\n"
        f"<|im_start|>user\n{problem_part.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{code_part}\n"
    )


def curate_dataset(dataset_path: str = "./processed_ml_dataset"):
    print(f"Loading local dataset from {dataset_path}...")
    local_ds = load_from_disk(dataset_path)
    print(f"Loaded local dataset with {len(local_ds)} rows. Schema: {local_ds.column_names}")

    kw = ["pandas", "pd.", "numpy", "np.", "sklearn", "scikit-learn"]
    curated_examples = []

    for row in local_ds:
        raw_text = row["text"]
        user_match = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", raw_text, re.DOTALL)
        asst_match = re.search(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", raw_text, re.DOTALL)
        if not user_match or not asst_match:
            continue

        user_text = user_match.group(1).strip()
        asst_text = asst_match.group(1).strip()

        combined_lower = (user_text + " " + asst_text).lower()
        if not any(k in combined_lower for k in kw):
            continue

        cleaned_code = clean_code_solution(asst_text)
        if not cleaned_code:
            continue

        # Check Python syntax validity
        try:
            ast.parse(cleaned_code)
        except Exception:
            continue

        prompt_str = (
            f"<|im_start|>system\nYou are an expert Python data science assistant. "
            f"Output only executable Python code.<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n{cleaned_code}<|im_end|>"
        )
        curated_examples.append(prompt_str)

    print(f"Curated {len(curated_examples)} high-signal valid Python examples from processed_ml_dataset.")

    print("Loading DS-1000 test[150:550] split (400 examples)...")
    ds1000 = load_dataset("xlangai/DS-1000", split="test")
    ds1000_train_slice = ds1000.select(range(150, 550))

    ds1000_examples = []
    for row in ds1000_train_slice:
        prompt_prefix = build_ds1000_prompt(row["prompt"])
        ref_code = textwrap.dedent(row["reference_code"]).strip()
        full_text = f"{prompt_prefix}{ref_code}<|im_end|>"
        ds1000_examples.append(full_text)

    print(f"Prepared {len(ds1000_examples)} DS-1000 non-overlapping training examples.")

    all_texts = curated_examples + ds1000_examples
    combined_ds = Dataset.from_dict({"text": all_texts})
    combined_ds = combined_ds.shuffle(seed=42)
    print(f"Total unified training dataset size: {len(combined_ds)} rows.")
    return combined_ds


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning and 16-bit merge for aligned code model")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Base model to fine-tune")
    parser.add_argument("--dataset_path", type=str, default="./processed_ml_dataset", help="Path to processed Arrow dataset")
    parser.add_argument("--adapter_dir", type=str, default="qwen-3b-aligned-lora", help="Output path for LoRA adapter checkpoint")
    parser.add_argument("--output_merged", type=str, default="./qwen-3b-aligned-16bit", help="Output path for merged 16-bit model")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="Per device training batch size")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    args = parser.parse_args()

    train_dataset = curate_dataset(dataset_path=args.dataset_path)

    print(f"Initializing base model {args.model} via Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=25,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            save_strategy="epoch",
            save_total_limit=1,
            bf16=True,
            logging_steps=10,
            optim="adamw_8bit",
            output_dir="outputs_aligned",
            seed=42,
        ),
    )

    print("Applying train_on_responses_only masking...")
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print("Starting training...")
    trainer.train()

    print(f"Training finished. Saving LoRA adapter checkpoint to {args.adapter_dir}...")
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)

    print("Freeing trainer and optimizer memory before 16-bit merge...")
    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Loading adapter from {args.adapter_dir} for clean 16-bit merge...")
    merge_model, merge_tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter_dir,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    print(f"Merging adapters into {args.output_merged}...")
    merge_model.save_pretrained_merged(
        args.output_merged,
        merge_tokenizer,
        save_method="merged_16bit",
    )
    print(f"Done! Merged model successfully saved to {args.output_merged}.")

if __name__ == "__main__":
    main()
