from unsloth import FastLanguageModel
import argparse
from datasets import concatenate_datasets, load_dataset

def format_chatml(row):
    prompt = row["instruction"]
    if "input" in row and isinstance(row["input"], str) and row["input"].strip() != "":
        prompt += "\n\n" + row["input"]
    response = row["output"]
    formatted_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
    return {"text": formatted_text}

def main():
    parser = argparse.ArgumentParser(description="Preload datasets and model")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Model name or path to preload")
    parser.add_argument("--output_dataset", type=str, default="./processed_ml_dataset", help="Path to save processed Arrow dataset")
    args = parser.parse_args()

    print("Getting datasets...")
    ds_dataset = load_dataset("ed001/ds-coder-instruct-v2", split="train[:1000]")
    py_dataset = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:1000]")

    print("Formatting data...")
    ds_formatted = ds_dataset.map(format_chatml, remove_columns=ds_dataset.column_names)
    py_formatted = py_dataset.map(format_chatml, remove_columns=py_dataset.column_names)

    final_dataset = concatenate_datasets([ds_formatted, py_formatted]).shuffle(seed=42)

    save_path = args.output_dataset
    print(f"Saving dataset to {save_path}...")
    final_dataset.save_to_disk(save_path)

    print(f"Loading model {args.model}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        load_in_4bit=True,
    )
    print("Setup completed successfully.")

if __name__ == "__main__":
    main()
