from unsloth import FastLanguageModel

print("Loading model and adapters...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "qwen-3b-ml-lora", 
    max_seq_length = 2048,
    load_in_4bit = True,
)

print("Merging adapters and saving as 16-bit model...")
model.save_pretrained_merged("qwen-3b-merged-16bit", tokenizer, save_method="merged_16bit")