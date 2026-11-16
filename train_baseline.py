from unsloth import FastLanguageModel
import argparse
import gc
import tempfile
import torch
from datasets import load_from_disk
from transformers import TrainingArguments
from trl import SFTTrainer

def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning and 16-bit merge for baseline model")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Base model to fine-tune")
    parser.add_argument("--dataset_path", type=str, default="./processed_ml_dataset", help="Path to processed Arrow dataset")
    parser.add_argument("--output_model", type=str, default="./Instruct_Baseline", help="Path for finalized 16-bit merged model")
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

    with tempfile.TemporaryDirectory() as temp_training_dir:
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
                output_dir=temp_training_dir,
                seed=42,
            ),
        )

        print("Starting baseline training...")
        trainer.train()

        # Save adapter to temporary directory for clean memory merge
        temp_adapter_path = f"{temp_training_dir}/adapter"
        model.save_pretrained(temp_adapter_path)
        tokenizer.save_pretrained(temp_adapter_path)

        print("Freeing trainer and optimizer memory from GPU...")
        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()

        print(f"Merging adapters into standalone 16-bit model: {args.output_model}...")
        merge_model, merge_tokenizer = FastLanguageModel.from_pretrained(
            model_name=temp_adapter_path,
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

    print(f"Done! Finalized model saved to {args.output_model} (no temporary adapters or checkpoints retained).")

if __name__ == "__main__":
    main()
