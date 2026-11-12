import time
from threading import Thread
from transformers import TextIteratorStreamer
from unsloth import FastLanguageModel

# 1. Load the model and tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "./qwen-3b-ml-lora", 
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

prompt = """<|im_start|>user
Write a python function to calculate the Fibonacci sequence.<|im_end|>
<|im_start|>assistant
"""
inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")

streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

generation_kwargs = dict(
    **inputs,
    streamer=streamer,
    max_new_tokens=512,
    use_cache=True,
    temperature=0.3,
)

thread = Thread(target=model.generate, kwargs=generation_kwargs)

print("Starting generation...")
start_time = time.perf_counter()
thread.start()

first_token = True
ttft = 0
token_count = 0
generated_text = ""

for new_token in streamer:
    if first_token and new_token.strip() != "":
        ttft = time.perf_counter() - start_time
        first_token = False
    
    generated_text += new_token
    token_count += 1
    
    print(new_token, end="", flush=True)

end_time = time.perf_counter()
total_time = end_time - start_time
generation_time = end_time - (start_time + ttft)


tps = (token_count - 1) / generation_time if generation_time > 0 else 0

print("\n\n--- BENCHMARK RESULTS ---")
print(f"Time To First Token (TTFT): {ttft:.3f} seconds")
print(f"Total Tokens Generated:     {token_count}")
print(f"Generation Speed:           {tps:.2f} Tokens / Second")
print(f"Total Response Time:        {total_time:.3f} seconds")