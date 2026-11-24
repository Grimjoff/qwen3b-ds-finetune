"""P2.8 one-time check that response-only loss masks exactly what it should. CPU only, no model needed.

For ChatML token ids: every token of every system/user turn and every `<|im_start|>assistant\n` header must have
label -100; every assistant content token, including the closing `<|im_end|>`, must have label == its input id.
"""


def expected_supervised(input_ids: list[int], header_ids: list[int], im_end_id: int) -> list[bool]:
    """True for positions that must be supervised: after each assistant header up to and incl. the next im_end
    (or the end of a truncated sequence)."""
    n, h = len(input_ids), len(header_ids)
    sup = [False] * n
    i = 0
    while i <= n - h:
        if input_ids[i:i + h] == header_ids:
            j = i + h
            while j < n:
                sup[j] = True
                if input_ids[j] == im_end_id:
                    break
                j += 1
            i = j + 1
        else:
            i += 1
    return sup


def check_label_mask(input_ids: list[int], labels: list[int], header_ids: list[int], im_end_id: int) -> list[str]:
    """Return a list of problems (empty = mask is correct)."""
    if len(input_ids) != len(labels):
        return [f"length mismatch: {len(input_ids)} ids vs {len(labels)} labels"]
    sup = expected_supervised(input_ids, header_ids, im_end_id)
    problems = []
    if not any(sup):
        problems.append("no assistant tokens found (header never matched)")
    for pos, (tid, lab, want) in enumerate(zip(input_ids, labels, sup)):
        if want and lab != tid:
            problems.append(f"pos {pos}: assistant token {tid} has label {lab} (should be supervised)")
        elif not want and lab != -100:
            problems.append(f"pos {pos}: prompt token {tid} has label {lab} (should be -100)")
    return problems[:10]


def check_dataset_masks(dataset, tokenizer, n: int = 8, max_len: int | None = None) -> dict:
    """Check the first `n` rows (`input_ids`, `labels`) of a collated-ready dataset. Raises on any problem.
    Returns a small JSON-able report incl. the decoded supervised text of the first row."""
    header_ids = tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    report = {"checked": 0, "supervised_tokens": 0, "total_tokens": 0, "example_supervised_text": None}
    for k in range(min(n, len(dataset))):
        ids, labs = list(dataset[k]["input_ids"]), list(dataset[k]["labels"])
        problems = check_label_mask(ids, labs, header_ids, im_end_id)
        if problems:
            raise AssertionError(f"label mask wrong in row {k}: {problems}")
        report["checked"] += 1
        report["total_tokens"] += len(ids)
        report["supervised_tokens"] += sum(l != -100 for l in labs)
        if k == 0:
            report["example_supervised_text"] = tokenizer.decode([l for l in labs if l != -100])
    return report
