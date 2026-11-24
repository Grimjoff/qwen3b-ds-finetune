from unsloth import FastLanguageModel
import argparse
import time
from threading import Thread
from transformers import TextIteratorStreamer

def main():
    parser = argparse.ArgumentParser(description="Run inference and measure TTFT/TPS")
    parser.add_argument("--model", type=str, default="./models/Instruct_Aligned", help="Model path or identifier")
    parser.add_argument("--prompt", type=str, default="Write a python function to calculate the Fibonacci sequence.", help="User prompt to send to the model")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature")
    args = parser.parse_args()

    print(f"Loading model: {args.model}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    formatted_prompt = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer([formatted_prompt], return_tensors="pt").to("cuda")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        temperature=args.temperature,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)

    print("Starting generation...\n")
    start_time = time.perf_counter()
    thread.start()

    first_token = True
    ttft = 0.0
    token_count = 0
    generated_text = ""

    for new_token in streamer:
        if first_token and new_token.strip() != "":
            ttft = time.perf_counter() - start_time
            first_token = False

        generated_text += new_token
        token_count += 1
        print(new_token, end="", flush=True)

    thread.join()
    end_time = time.perf_counter()
    total_time = end_time - start_time
    generation_time = max(total_time - ttft, 1e-6)

    tps = (token_count - 1) / generation_time if generation_time > 0 and token_count > 1 else 0

    print("\n\n--- BENCHMARK RESULTS ---")
    print(f"Time To First Token (TTFT): {ttft:.3f} seconds")
    print(f"Total Tokens Generated:     {token_count}")
    print(f"Generation Speed:           {tps:.2f} tok/s")
    print(f"Total Latency:              {total_time:.3f} seconds")

if __name__ == "__main__":
    main()
