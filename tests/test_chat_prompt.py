from modelquant.ds1000_common import SYSTEM_PROMPT, build_chat_prompt, build_ds1000_prompt


def test_chat_prompt_has_training_system_prompt():
    p = build_chat_prompt("hi")
    assert p.startswith(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n")
    assert p.endswith("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")


def test_chat_and_ds1000_prompts_share_system_header():
    header = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    assert build_ds1000_prompt("Problem:\nx\nA:\n<code>\nimport numpy as np\n</code>").startswith(header)
    assert build_chat_prompt("x").startswith(header)
