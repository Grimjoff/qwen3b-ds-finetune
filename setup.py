# Preloads every needed Dataset + Model once

from datasets import load_dataset, concatenate_datasets
from unsloth import FastLanguageModel

def format_chatml(row):
    prompt = row["instruction"]
    if "input" in row and isinstance(row["input"], str) and row["input"].strip() != "":
        prompt += "\n\n" + row["input"]
    response = row["output"]
    formatted_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
    return {"text": formatted_text}

print("Getting datasets...")
ds_dataset = load_dataset("ed001/ds-coder-instruct-v2", split="train[:1000]")
py_dataset = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:1000]")

print("Formatting data...")
ds_formatted = ds_dataset.map(format_chatml, remove_columns=ds_dataset.column_names)
py_formatted = py_dataset.map(format_chatml, remove_columns=py_dataset.column_names)

final_dataset = concatenate_datasets([ds_formatted, py_formatted]).shuffle(seed=42)

save_path = "./processed_ml_dataset"
final_dataset.save_to_disk(save_path)

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-Coder-3B-Instruct",
    load_in_4bit = True,
)