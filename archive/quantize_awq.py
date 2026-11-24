import argparse

def main():
    parser = argparse.ArgumentParser(description="AWQ Context-Aware Calibration and Quantization")
    parser.add_argument("--model", type=str, default="./models/Instruct_Aligned", help="Path to 16-bit merged model")
    parser.add_argument("--output_dir", type=str, default="./models/qwen-3b-custom-AWQ", help="Path to save AWQ quantized model")
    parser.add_argument("--dataset_path", type=str, default="./processed_ml_dataset", help="Dataset path for calibration")
    parser.add_argument("--calib_samples", type=int, default=128, help="Number of calibration samples")
    args = parser.parse_args()

    import unsloth  # Ensures torchao compatibility patch is active
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    from datasets import load_from_disk

    print(f"Loading 16-bit model and tokenizer from {args.model}...")
    model = AutoAWQForCausalLM.from_pretrained(
        args.model,
        low_cpu_mem_usage=True,
        device_map="cuda",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f"Loading calibration dataset from {args.dataset_path}...")
    dataset = load_from_disk(args.dataset_path)
    calib_data = dataset["text"][:args.calib_samples]

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    print("Running AWQ context-aware calibration and quantization...")
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_data,
    )

    print(f"Saving finalized AWQ model to {args.output_dir}...")
    model.save_quantized(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Success! AWQ model is ready for deployment.")

if __name__ == "__main__":
    main()
