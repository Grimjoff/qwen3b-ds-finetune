import argparse
from unsloth import FastLanguageModel

def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapters into 16-bit standalone model")
    parser.add_argument("--model", type=str, default="qwen-3b-aligned-lora", help="Path to LoRA checkpoint or adapter directory")
    parser.add_argument("--output_dir", type=str, default="./qwen-3b-aligned-16bit", help="Path to save merged 16-bit model")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length")
    args = parser.parse_args()

    print(f"Loading adapter model from {args.model}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    print(f"Merging adapters and saving as 16-bit model to {args.output_dir}...")
    model.save_pretrained_merged(args.output_dir, tokenizer, save_method="merged_16bit")
    print(f"Successfully saved merged 16-bit model to {args.output_dir}")

if __name__ == "__main__":
    main()
