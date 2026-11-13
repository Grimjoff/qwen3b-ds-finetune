from datasets import load_from_disk
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
dataset = load_from_disk("./processed_ml_dataset")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-Coder-3B-Instruct",
    max_seq_length =  2048,
    load_in_4bit = True,
)


model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    dataset_num_proc = 2,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4, 
        warmup_ratio = 0.05,
        num_train_epochs = 2, 
        learning_rate = 1e-4,
        lr_scheduler_type = "cosine",
        weight_decay = 0.01,
        save_strategy = epoch,
        bf16 = True,
        logging_steps = 1,
        optim = "adamw_8bit", 
        output_dir = "outputs",
        seed = 42,
    ),
)

trainer.train()
model.save_pretrained("qwen-3b-ml-lora_full")
tokenizer.save_pretrained("qwen-3b-ml-lora_full")
print("Training complete! Adapters saved to ./qwen-3b-ml-lora_full")