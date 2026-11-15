from unsloth import FastLanguageModel
import argparse
from datasets import load_from_disk
from transformers import TrainingArguments
from trl import SFTTrainer

def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen2.5")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Base model to fine-tune")
    parser.add_argument("--dataset_path", type=str, default="./processed_ml_dataset", help="Path to processed Arrow dataset")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Trainer checkpoint directory")
    parser.add_argument("--adapter_dir", type=str, default="qwen-3b-ml-lora_full", help="Directory to save fine-tuned LoRA adapters")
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
            save_strategy="epoch",
            bf16=True,
            logging_steps=1,
            optim="adamw_8bit",
            output_dir=args.output_dir,
            seed=42,
        ),
    )

    trainer.train()
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    print(f"Training complete! Adapters saved to ./{args.adapter_dir}")

if __name__ == "__main__":
    main()
