"""P2.1: is a merged model = original bf16 weights + LoRA delta, or dequantized NF4 weights + delta?

CPU only. Compares a merged model dir with the bf16 base. Reports:
  * non-LoRA tensors: exact match fraction / max abs diff
  * LoRA-targeted matrices: numerical rank of (merged - base) (clean merge: <= r; NF4 error: full rank)
  * with --adapter: bit-equality with bf16(W0+BA) vs bf16(NF4(W0)+BA). Rank of the delta is confounded by bf16
    rounding (rounding noise ~ delta size), so it is only reported, not used as the verdict.
Usage: python scripts/check_merge.py --merged models/Instruct_Baseline [--adapter models/Instruct_Baseline] [--layers 0 17 35]
"""
import argparse, json, re, glob, os
import torch
from safetensors import safe_open

LORA = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.2844413816928864,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236450, 1.0])
BASE = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen2.5-3B-Instruct/snapshots/*"))[0]


def index(d):
    m = {}
    for p in glob.glob(os.path.join(d, "*.safetensors")):
        if "adapter" in os.path.basename(p):
            continue
        with safe_open(p, "pt") as f:
            for k in f.keys():
                m[k] = p
    return m


def get(m, k):
    with safe_open(m[k], "pt") as f:
        return f.get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 17, 35])
    ap.add_argument("--out")
    a = ap.parse_args()
    bi, mi = index(a.base), index(a.merged)
    ad = None
    if a.adapter:
        cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
        scale = cfg["lora_alpha"] / cfg["r"]
        ad = {}
        with safe_open(os.path.join(a.adapter, "adapter_model.safetensors"), "pt") as f:
            for k in f.keys():
                ad[k] = f.get_tensor(k)
        r = cfg["r"]
    res = {"non_lora": {}, "lora": {}}
    for k in ("model.embed_tokens.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight",
              "model.layers.17.post_attention_layernorm.weight"):
        if k in mi and k in bi:
            d = (get(mi, k).float() - get(bi, k).float()).abs().max().item()
            res["non_lora"][k] = d
    # lm_head tied in 3B
    res["lm_head_in_merged"] = "lm_head.weight" in mi
    for L in a.layers:
        for mod in ("self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj", "mlp.gate_proj"):
            k = f"model.layers.{L}.{mod}.weight"
            W0, W1 = get(bi, k).float(), get(mi, k).float()
            D = W1 - W0
            s = torch.linalg.svdvals(D)
            tol = s[0] * 1e-2
            e = {"frac_changed": (D != 0).float().mean().item(),
                 "rank_1pct": int((s > tol).sum()), "rank_full": min(D.shape),
                 "top_r_energy": (s[:16] ** 2).sum().item() / (s ** 2).sum().item(),
                 "rel_delta": (D.norm() / W0.norm()).item()}
            if ad is not None:
                pre = "base_model.model." + k[:-len(".weight")]
                Dl = (ad[pre + ".lora_B.weight"].float() @ ad[pre + ".lora_A.weight"].float()) * scale
                e["rel_resid_vs_BA"] = ((D - Dl).norm() / Dl.norm()).item()
                e["bf16_noise_floor"] = (W0.abs().mean() * 2 ** -8).item()
                # Rank of D is NOT a clean test: bf16 rounding of W0+BA is as large as the delta. Instead test
                # bit-equality with bf16(W0 + BA) (clean hypothesis) and with bf16(deq_nf4(W0) + BA).
                clean = (W0 + Dl).to(torch.bfloat16)
                e["eq_clean_bf16"] = (clean == get(mi, k)).float().mean().item()
                e["maxerr_clean_vs_merged"] = (clean.float() - W1).abs().max().item()
                x = W0.reshape(-1, 64)
                am = x.abs().max(1, keepdim=True).values
                dq = (NF4[((x / am).unsqueeze(-1) - NF4).abs().argmin(-1)] * am).reshape(W0.shape)
                e["nf4_rel_err_of_base"] = ((dq - W0).norm() / W0.norm()).item()
                e["eq_nf4_bf16"] = ((dq + Dl).to(torch.bfloat16) == get(mi, k)).float().mean().item()
            res["lora"][k] = e
            print(k, e, flush=True)
    print(json.dumps(res["non_lora"], indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
