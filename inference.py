from unsloth import FastLanguageModel
import argparse
import time
from threading import Thread
from transformers import TextIteratorStreamer

from modelquant.ds1000_common import build_chat_prompt, build_ds1000_prompt


def build_prompt(user_text: str, ds1000: bool) -> str:
    """Same system prompt / chat format as training and eval (see modelquant/ds1000_common.py)."""
    return build_ds1000_prompt(user_text) if ds1000 else build_chat_prompt(user_text)


def build_generation_kwargs(max_new_tokens: int, do_sample: bool, temperature: float) -> dict:
    """Greedy by default (matches eval). Temperature is only passed when sampling, otherwise
    transformers silently ignores it."""
    kwargs = dict(max_new_tokens=max_new_tokens, use_cache=True, do_sample=do_sample)
    if do_sample:
        kwargs["temperature"] = temperature
    return kwargs


def main():
    parser = argparse.ArgumentParser(description="Run inference and measure TTFT/TPS")
    parser.add_argument("--model", type=str, default="./models/Instruct_Aligned", help="Model path or identifier")
    parser.add_argument("--prompt", type=str, default="Write a python function to calculate the Fibonacci sequence.", help="User prompt to send to the model")
    parser.add_argument("--ds1000", action="store_true", help="Treat --prompt as a raw DS-1000 prompt and format it exactly like eval_ds1000.py")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum new tokens to generate")
    parser.add_argument("--do_sample", action="store_true", help="Sample instead of greedy decoding (eval is greedy)")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature (only with --do_sample)")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load 4-bit (default is 16-bit, like eval)")
    args = parser.parse_args()

    from modelquant.merged_cache import resolve_for_load  # adapter-only storage: rebuilt on demand, deleted at exit
    args.model = resolve_for_load(args.model)
    print(f"Loading model: {args.model} ({'4-bit' if args.load_in_4bit else '16-bit'})...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=4096,
        load_in_4bit=args.load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    formatted_prompt = build_prompt(args.prompt, args.ds1000)
    inputs = tokenizer([formatted_prompt], return_tensors="pt").to("cuda")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        **build_generation_kwargs(args.max_new_tokens, args.do_sample, args.temperature),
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
