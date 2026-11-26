"""P6.1: speculative-decoding loop, metrics and record schema (CPU, fakes only)."""
import itertools

import pytest

from modelquant import spec_decode as sd

VOCAB = 11


def _truth(prefix: list[int]) -> int:
    """Deterministic 'target' next-token rule depending on the whole prefix."""
    return (sum(prefix) * 7 + len(prefix) * 3) % VOCAB


class FakeLM:
    """StepModel over a deterministic rule; `noise` makes it disagree with the truth on some positions."""

    def __init__(self, noise=0, stop=None):
        self.ctx, self.length, self.noise, self.passes, self.fed = [], 0, noise, 0, 0

    def reset(self):
        self.ctx, self.length = [], 0

    def extend(self, tokens):
        self.passes += 1; self.fed += len(tokens)
        out = []
        for t in tokens:
            self.ctx.append(t)
            nxt = _truth(self.ctx)
            if self.noise and len(self.ctx) % self.noise == 0:
                nxt = (nxt + 1) % VOCAB
            out.append(nxt)
        self.length = len(self.ctx)
        return out

    def truncate(self, length):
        self.ctx = self.ctx[:length]; self.length = length


PROMPT = [1, 2, 3, 4]


@pytest.mark.parametrize("noise", [0, 2, 5])
@pytest.mark.parametrize("k", [1, 3, 6])
@pytest.mark.parametrize("stop", [set(), {0}, {5, 9}])
def test_lossless_vs_plain(noise, k, stop):
    ref = sd.plain_greedy(FakeLM(), PROMPT, stop, 40)
    res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM(noise=noise)), PROMPT, k, stop, 40)
    assert res["tokens"] == ref["tokens"] and res["stop_reason"] == ref["stop_reason"]
    assert res["accepted"] <= res["proposed"]
    assert res["target_passes"] <= ref["target_passes"]


def test_perfect_draft_alpha_one_and_pass_count():
    res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM()), PROMPT, 4, set(), 21)
    assert res["accepted"] == res["proposed"] and len(res["tokens"]) == 21
    # 1 prefill token + ceil(20 / 5) verification passes
    assert res["target_passes"] == 1 + 4


def test_bad_draft_still_correct_and_alpha_low():
    ref = sd.plain_greedy(FakeLM(), PROMPT, set(), 30)
    res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM(noise=1)), PROMPT, 4, set(), 30)
    assert res["tokens"] == ref["tokens"] and res["accepted"] == 0 and res["target_passes"] == 30


def test_max_new_tokens_respected_exactly():
    for m in (1, 2, 3, 7):
        res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM()), PROMPT, 4, set(), m)
        assert len(res["tokens"]) == m and res["stop_reason"] == "MAX_TOKENS"


def test_stop_token_excluded_and_eos_reason():
    ref = sd.plain_greedy(FakeLM(), PROMPT, {5}, 100)
    res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM()), PROMPT, 5, {5}, 100)
    assert res["tokens"] == ref["tokens"] and 5 not in res["tokens"] and res["stop_reason"] == "EOS_TOKEN"


def test_prompt_lookup_function():
    seq = [9, 1, 2, 3, 7, 7, 1, 2, 3]
    assert sd.prompt_lookup(seq, 2) == [7, 7]
    assert sd.prompt_lookup([1, 2, 3], 3) == []
    assert sd.prompt_lookup(seq, 2, max_ngram=1) == [7, 7]


def test_prompt_lookup_proposer_lossless_and_copies():
    # a "target" that copies the prompt cyclically: lookup should accept nearly everything
    prompt = [1, 2, 3, 4, 5, 1, 2, 3]

    class Cyc(FakeLM):
        def extend(self, tokens):
            out = []
            for t in tokens:
                self.ctx.append(t)
                out.append(self.ctx[-5] if len(self.ctx) >= 5 else 0)
            self.length = len(self.ctx)
            return out

    ref = sd.plain_greedy(Cyc(), prompt, set(), 20)
    res = sd.speculative_greedy(Cyc(), sd.PromptLookupProposer(), prompt, 4, set(), 20)
    assert res["tokens"] == ref["tokens"] and res["draft_passes"] == 0 and res["accepted"] > 0


def test_k_validation():
    with pytest.raises(ValueError):
        sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM()), PROMPT, 0, set(), 5)


def test_expected_tokens_formula():
    assert sd.expected_tokens_per_pass(0.0, 4) == 1.0
    assert sd.expected_tokens_per_pass(1.0, 4) == 5.0
    assert sd.expected_tokens_per_pass(0.5, 1) == pytest.approx(1.5)


def test_select_subset_matches_latency_rule():
    import random
    idx = list(range(100, 200))
    assert sd.select_subset(idx, 10) == sorted(random.Random(0).sample(idx, 10))
    assert sd.select_subset(idx, 1000) == idx


def _tasks(n=6, k=4, bad=()):
    ticks = itertools.count()
    clk = lambda: next(ticks) * 0.1  # noqa: E731
    tasks, plains = [], []
    for i in range(n):
        ref = sd.plain_greedy(FakeLM(), PROMPT, set(), 12, clock=clk)
        res = sd.speculative_greedy(FakeLM(), sd.ModelProposer(FakeLM(noise=3)), PROMPT, k, set(), 12, clock=clk)
        meta = {"dataset_index": i, "problem_id": i, "library": "Numpy", "in_latency_subset": True}
        plains.append(sd.problem_record(ref, meta, 4, 1.0, None))
        r = res if i not in bad else {**res, "tokens": res["tokens"][:-1] + [99]}
        tasks.append(sd.problem_record(r, meta, 4, 1.0, ref["tokens"]))
    return tasks, plains


def test_record_summary_and_validation():
    tasks, plains = _tasks(bad={2})
    rec = sd.build_record({"k": 4}, tasks, 4, plains)
    sd.validate_record(rec)
    s = rec["summary"]
    assert s["spec"]["lossless_checked"] == 6 and s["spec"]["lossless_mismatches"] == 1
    assert tasks[2]["first_mismatch"] == 11
    assert 0 < s["spec"]["alpha"] < 1 and s["spec"]["alpha_ci95"][0] <= s["spec"]["alpha"] <= s["spec"]["alpha_ci95"][1]
    assert s["plain"]["alpha"] is None and s["speedup"]["n_pairs"] == 6
    assert s["spec"]["tokens_per_target_pass"] > 1.0
    assert rec["metadata"]["mode"] == "spec_decode"


def test_validate_rejects_bad():
    tasks, _ = _tasks(2)
    with pytest.raises(ValueError):
        sd.validate_record({"metadata": {}})
    tasks[0]["accepted"] = tasks[0]["proposed"] + 1
    with pytest.raises(ValueError):
        sd.validate_record(sd.build_record({}, tasks, 4))


def test_bootstrap_ci_degenerate():
    assert sd.bootstrap_ci([0.5] * 10) == (0.5, 0.5)
    assert sd.bootstrap_ci([])[0] != sd.bootstrap_ci([])[0]  # nan


def test_hf_step_model_matches_full_forward_tiny_random():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    try:
        tr.Qwen2ForCausalLM  # noqa: B018  (fails in envs where torch/transformers versions mismatch)
    except Exception as e:
        pytest.skip(f"transformers Qwen2 not importable here: {type(e).__name__}")
    cfg = tr.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    tgt = tr.Qwen2ForCausalLM(cfg).eval()
    torch.manual_seed(1)
    dr = tr.Qwen2ForCausalLM(cfg).eval()
    prompt = [3, 5, 7, 11, 13]
    ref = sd.plain_greedy(sd.HFStepModel(tgt, "cpu"), prompt, set(), 24)
    # reference without any cache machinery
    ids = list(prompt)
    for _ in range(24):
        with torch.no_grad():
            ids.append(int(tgt(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    assert ref["tokens"] == ids[len(prompt):]
    for proposer in (sd.ModelProposer(sd.HFStepModel(dr, "cpu")), sd.ModelProposer(sd.HFStepModel(tgt, "cpu"))):
        res = sd.speculative_greedy(sd.HFStepModel(tgt, "cpu"), proposer, prompt, 4, set(), 24)
        assert res["tokens"] == ref["tokens"]
    assert res["accepted"] == res["proposed"]  # draft == target


# ---- HFStepModel output/cache robustness (fake torch models, CPU) ----------------------------------

class _Out:
    def __init__(self, logits, cache):
        self.logits, self.past_key_values = logits, cache


class _DynLike:
    """DynamicCache stand-in: one [1,1,seq,1] tensor of token ids, in-place crop."""
    def __init__(self, t):
        self.t = t

    def crop(self, n):
        self.t = self.t[..., :n, :]


def _make_fake(style, noise=0):
    torch = pytest.importorskip("torch")

    class Fake:
        def __init__(self):
            self.cache_types = []

        def __call__(self, input_ids, position_ids=None, past_key_values=None, use_cache=None, return_dict=None):
            assert use_cache is True and return_dict is True
            new = input_ids.float().reshape(1, 1, -1, 1)
            if past_key_values is None:
                old = new[..., :0, :]
            elif style == "dyn":
                assert isinstance(past_key_values, _DynLike)
                old = past_key_values.t
            else:
                assert isinstance(past_key_values, tuple)
                old = past_key_values[0][0]
            assert position_ids[0, 0].item() == old.shape[2]  # positions continue from the (cropped) cache
            full = torch.cat([old, new], dim=2)
            ctx = [int(v) for v in full.reshape(-1)]
            logits = torch.zeros(1, new.shape[2], VOCAB)
            for j in range(new.shape[2]):
                pre = ctx[:old.shape[2] + j + 1]
                nxt = _truth(pre)
                if noise and len(pre) % noise == 0:
                    nxt = (nxt + 1) % VOCAB
                logits[0, j, nxt] = 1.0
            if style == "dyn":
                return _Out(logits, _DynLike(full))
            if style == "tuple":  # Unsloth-like: plain tuple, legacy cache, extra trailing element
                return (logits, ((full, full),), None)
            return _Out(logits, ((full, full),))  # ModelOutput-like with legacy tuple cache
    return Fake()


@pytest.mark.parametrize("style", ["modeloutput", "tuple", "dyn"])
@pytest.mark.parametrize("noise", [0, 3])
@pytest.mark.parametrize("k", [1, 4])
def test_hf_step_model_output_styles_lossless(style, noise, k):
    pytest.importorskip("torch")
    stop = {5}
    tgt = lambda: sd.HFStepModel(_make_fake(style), "cpu")
    ref = sd.plain_greedy(tgt(), PROMPT, stop, 30)
    assert ref["tokens"] == sd.plain_greedy(FakeLM(), PROMPT, stop, 30)["tokens"]
    res = sd.speculative_greedy(tgt(), sd.ModelProposer(sd.HFStepModel(_make_fake(style, noise), "cpu")),
                                PROMPT, k, stop, 30)
    assert res["tokens"] == ref["tokens"]


def test_crop_cache_both_kinds():
    torch = pytest.importorskip("torch")
    t = torch.arange(6.).reshape(1, 1, 6, 1)
    assert sd._crop_cache(((t, t),), 2)[0][0].shape[2] == 2
    d = _DynLike(t)
    assert sd._crop_cache(d, 3) is d and d.t.shape[2] == 3
    assert sd._crop_cache(None, 1) is None


def test_micro_alpha_ci_contains_point_estimate_on_skewed_data():
    # few long problems with high alpha, many short ones with low alpha: macro mean << micro
    base = {"generated_tokens": 1, "target_passes": 1, "ttft": 0., "total": 0., "tps": 0., "peak_vram_mb": 0.}
    tasks = [{**base, "proposed": 400, "accepted": 360, "dataset_index": i} for i in range(5)]
    tasks += [{**base, "proposed": 4, "accepted": 1 if i % 3 == 0 else 0, "dataset_index": 10 + i} for i in range(60)]
    s = sd.summarize(tasks, 4)
    lo, hi = s["alpha_ci95"]
    assert lo <= s["alpha"] <= hi
    macro = sum(t["accepted"] / t["proposed"] for t in tasks) / len(tasks)
    assert abs(macro - s["alpha"]) > 0.3  # the old per-problem-ratio CI would have excluded the point estimate


def test_bootstrap_ratio_ci_edge():
    lo, hi = sd.bootstrap_ratio_ci([], [])
    assert lo != lo and hi != hi  # nan
    assert sd.bootstrap_ratio_ci([2, 2], [4, 4]) == (0.5, 0.5)


def test_select_mismatch_indices_and_tag():
    rec = {"tasks": [{"dataset_index": 3, "matches_plain_greedy": True}, {"dataset_index": 7, "matches_plain_greedy": False},
                     {"dataset_index": 9}, {"dataset_index": 12, "matches_plain_greedy": False}]}
    assert sd.select_mismatch_indices(rec) == [7, 12]
    assert sd.result_tag("T", "D", 4, "mismatch") == "T__D_k4_mismatch"
    assert sd.result_tag("T", None, 4, "fold") == "T__lookup_k4_fold"
    assert sd.result_tag("T", "D", 4, "mismatch") != sd.result_tag("T", "D", 4, "fold")


def test_rescore_tasks_with_fake_runner():
    tasks = [{"dataset_index": 1, "library": "Numpy", "problem_id": 1, "plain_text": "a", "spec_text": "a"},
             {"dataset_index": 2, "library": "Numpy", "problem_id": 2, "plain_text": "ok", "spec_text": "bad", "first_mismatch": 5},
             {"dataset_index": 3, "library": "Pandas", "problem_id": 3, "plain_text": "bad", "spec_text": "ok"},
             {"dataset_index": 4, "library": "Pandas", "problem_id": 4, "plain_text": "ok", "spec_text": "ok2"},
             {"dataset_index": 5, "library": "Pandas", "problem_id": 5, "plain_text": "ok", "spec_text": "bad"},
             {"dataset_index": 6, "library": "Pandas", "problem_id": 6}]
    rows = {t["dataset_index"]: {"row": t["dataset_index"]} for t in tasks}
    seen = []

    def score(rs, ts):
        assert len(rs) == len(ts)
        seen.append([r["row"] for r in rs])
        for t in ts:
            t["passed"] = t["raw_output"].startswith("ok"); t["status"] = "x"
    tab = sd.rescore_tasks(tasks, rows, score)
    assert seen == [[2, 3, 4, 5], [2, 3, 4, 5]]
    assert (tab["n_mismatched"], tab["plain_pass"], tab["spec_pass"], tab["flipped"]) == (4, 3, 2, 3)
    assert tab["only_plain_pass"] == [2, 5] and tab["only_spec_pass"] == [3]
    assert tab["n_tasks_with_text"] == 5 and tab["n_identical_text"] == 1
    assert 0 < tab["mcnemar_p"] <= 1
    assert sd.rescore_tasks([], {}, score)["n_mismatched"] == 0


def test_result_tag_4bit_draft_distinct():
    assert sd.result_tag("T", "D", 4, "subset", draft_4bit=True) == "T__D-4bit_k4_subset"
    assert sd.result_tag("T", "D", 4, "subset", draft_4bit=True) != sd.result_tag("T", "D", 4, "subset")
    assert sd.result_tag("T", None, 4, "subset", draft_4bit=True) == "T__lookup_k4_subset"


def _rec(draft, mode, scope="subset", p4=False, mism=2):
    return {"metadata": {"target": "models/T", "draft": draft, "draft_mode": mode, "num_draft": 4, "scope": scope,
                         "precision": "16bit", "draft_precision": "4bit" if p4 else "16bit"},
            "summary": {"spec": {"n_problems": 50, "alpha": 0.6, "alpha_ci95": [0.5, 0.7], "tokens_per_target_pass": 2.5,
                                 "lossless_checked": 50, "lossless_mismatches": mism, "peak_vram_mb": 7168.0,
                                 "decode_tps_p50": 33.04, "latency_p50_sec": 0.856, "latency_p95_sec": 4.49},
                        "speedup": {"latency_speedup": 0.8, "latency_speedup_ci95": [0.7, 0.9]}}}


def test_spec_table_lines():
    assert sd.spec_table_lines([]) == []
    assert sd.spec_table_lines([_rec("D", "model", scope="mismatch")]) == []
    t = sd.spec_table_lines([_rec("unsloth/D", "model", p4=True), _rec(None, "prompt_lookup", mism=None)])
    assert len(t) == 4 and t[0].startswith("| Target")
    assert "D (4-bit)" in t[2] and "prompt lookup" in t[3] and "n/a" in t[3]  # sorted by draft name
    assert "33.0" in t[2] and "0.86 / 4.49" not in t[2] and "0.86/4.49" in t[2]
