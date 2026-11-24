from unsloth import FastLanguageModel
import argparse
import gc
import shutil
import torch
from pathlib import Path
from datasets import load_from_disk
from transformers import TrainingArguments
from trl import SFTTrainer

def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning and 16-bit merge for baseline model")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Base model to fine-tune")
    parser.add_argument("--dataset_path", type=str, default="./processed_ml_dataset", help="Path to processed Arrow dataset")
    parser.add_argument("--output_model", type=str, default="./models/Instruct_Baseline", help="Path for finalized 16-bit merged model")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    print(f"Loading dataset from {args.dataset_path}...")
    dataset = load_from_disk(args.dataset_path)

    print(f"Loading base model: {args.model}...")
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

    # Use a fixed adapter path next to the output model so the merge step
    # is reliable on Windows (avoids tempfile locking issues). It is cleaned
    # up automatically after a successful merge.
    adapter_path = Path(args.output_model + "_adapter")
    adapter_path.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=25,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            save_strategy="no",
            bf16=True,
            logging_steps=10,
            optim="adamw_8bit",
            output_dir=str(adapter_path),
            seed=42,
        ),
    )

    print("Starting baseline training...")
    trainer.train()

    # Save adapter to fixed path before freeing GPU memory
    print(f"Saving LoRA adapter to {adapter_path}...")
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    print("Freeing trainer and optimizer memory from GPU...")
    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Merging adapters into standalone 16-bit model: {args.output_model}...")
    merge_model, merge_tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_path),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    merge_model.save_pretrained_merged(
        args.output_model,
        merge_tokenizer,
        save_method="merged_16bit",
    )
    del merge_model
    gc.collect()
    torch.cuda.empty_cache()

    # P2.1: keep the adapter (the artifact worth publishing); adapters/ is gitignored.
    keep_path = Path("adapters") / Path(args.output_model).name
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(keep_path, ignore_errors=True)
    shutil.move(str(adapter_path), str(keep_path))
    print(f"Adapter kept at {keep_path}")

    print(f"Done! Finalized model saved to {args.output_model} (adapter kept under adapters/).")

if __name__ == "__main__":
    main()
