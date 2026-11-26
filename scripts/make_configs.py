"""Render the P2.3 / P2.10 / seed run configs once the gates are decided (CPU only, no GPU, writes only YAML).

The Gate placeholders of TASKS.md "Retrain schedule" become arguments: `--method` (Gate C: sft|rft), `--base`
(Gate B: q3b|c3b), `--style` (Gate A: raw|inline). Every arm is derived from the existing "mix" config of that
recipe (configs/sft-mix-<style>-<base>-s42.yaml, or configs/rft-mix-<base>-s42.yaml, falling back to the staged
scripts/patches/rft-configs/), so it is identical to its mix arm except for the data change named by the arm.

Arms (`--run` is a shortcut for one or more arms):
  ds          R5   DS-1000/RFT rows only (no generic rows)                        works on the current code (sft)
  dsx3        R6   DS rows repeated x3 + curated generic                          needs p2.3-data-options.patch
  dsonlyx3    -    DS rows repeated x3, no generic (Gate D equal-steps control)
  generic     R6   generic rows only                                              works on the current code
  nonumpy     R10  final recipe without Numpy rows (held-out library)             needs p2.3-data-options.patch
  sizematched R11  final recipe minus as many random non-Numpy rows as Numpy has  needs p2.3-data-options.patch
  seed        R8/9 the final recipe with `--seed N` (no data change)
`--data mix|ds` picks which data arm the final recipe uses (nonumpy/sizematched/seed only; Gate D).
Any rft-based arm also needs p2.4-rft-source.patch. The script refuses to write a config the active code would
silently ignore (unknown `data` keys pass validation but do nothing) unless --allow_unpatched.

  python scripts/make_configs.py --method sft --base c3b --style inline --run R5
  python scripts/make_configs.py --method rft --base c3b --style inline --data ds --run R10 R11
  python scripts/make_configs.py --method sft --base c3b --style inline --data mix --arm seed --seed 1
"""
import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/make_configs.py` finds the modelquant package
STAGED = ROOT / "scripts" / "patches" / "rft-configs"
BASES = {"q3b": "unsloth/Qwen2.5-3B-Instruct", "c3b": "unsloth/Qwen2.5-Coder-3B-Instruct"}
ARMS = ("ds", "dsx3", "dsonlyx3", "generic", "nonumpy", "sizematched", "seed")
RUNS = {"R5": ["ds"], "R6": ["dsx3", "generic"], "R10": ["nonumpy"], "R11": ["sizematched"]}
NEW_KEYS = ("repeat", "exclude_libraries", "drop_random_like")
P24 = "scripts/patches/p2.4-rft-source.patch"
P23 = "scripts/patches/p2.3-data-options.patch"


def source_config_path(method: str, base: str, style: str, configs_dir: Path = ROOT / "configs") -> Path:
    name = f"sft-mix-{style}-{base}-s42.yaml" if method == "sft" else f"rft-mix-{base}-s42.yaml"
    for d in (configs_dir, STAGED):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"no mix config {name} in {configs_dir} or {STAGED}")


def run_name(method: str, base: str, style: str, tag: str, seed: int) -> str:
    parts = [method, tag] + ([style] if method == "sft" and tag != "generic" else []) + [base, f"s{seed}"]
    return "-".join(parts)


def derive(cfg: dict, arm: str, method: str, base: str, style: str, data: str = "mix", seed: int | None = None) -> dict:
    """Return the config of `arm` derived from the mix config `cfg` (a raw YAML dict). Pure."""
    if arm not in ARMS or data not in ("mix", "ds"):
        raise ValueError(f"arm must be one of {ARMS} and data mix|ds")
    out = copy.deepcopy(cfg)
    d = out.setdefault("data", {})
    ds_src = "rft" if method == "rft" else "ds1000"
    mix_sources = list(d.get("sources") or [ds_src, "generic_curated"])
    if ds_src not in mix_sources:
        raise ValueError(f"source config does not use {ds_src}: {mix_sources}")
    seed = cfg.get("seed", 42) if seed is None else seed
    out["seed"] = seed
    if method == "rft":
        d["target_style"] = style
    if arm == "ds":
        d["sources"] = [ds_src]
        tag = "ds"
    elif arm == "dsx3":
        d["sources"] = mix_sources
        d["repeat"] = {ds_src: 3}
        tag = "dsx3"
    elif arm == "dsonlyx3":       # Gate D equal-steps control: DS rows x3, no generic rows (~ mix step count)
        d["sources"] = [ds_src]
        d["repeat"] = {ds_src: 3}
        tag = "dsonlyx3"
    elif arm == "generic":
        d["sources"] = [s for s in mix_sources if s.startswith("generic")]
        d["validation"] = False      # validation needs a ds1000/rft source; val_curve.py still evaluates checkpoints
        d.pop("rft_path", None)
        tag = "generic"
    else:
        d["sources"] = [ds_src] if data == "ds" else mix_sources
        if arm == "nonumpy":
            d["exclude_libraries"] = ["Numpy"]
        elif arm == "sizematched":
            d["drop_random_like"] = ["Numpy"]
        tag = data if arm == "seed" else f"{data}-{arm}"
    out["run_name"] = run_name(method, base, style, tag, seed)
    out["base_model"] = BASES[base]
    return out


def needs_patch(cfg: dict) -> list[str]:
    """Which pending patches (in apply order) the rendered config needs; empty when the active code handles it."""
    d, need = cfg["data"], []
    if "rft" in d.get("sources", []):
        need.append(P24)
    if any(k in d for k in NEW_KEYS):
        need.append(P23)
    return need


def patches_applied() -> dict[str, bool]:
    from modelquant.train_config import DEFAULTS
    from modelquant.train_data import SOURCES
    return {P24: "rft" in SOURCES, P23: "exclude_libraries" in DEFAULTS["data"]}


def render(cfg: dict, arm: str, mix_path: Path) -> str:
    try:
        rel = mix_path.relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(mix_path)
    head = (f"# Rendered by scripts/make_configs.py (arm {arm}) from {rel}.\n"
            f"# Identical to that mix config except base/seed/name and the data change of this arm (tests enforce it).\n")
    return head + yaml.safe_dump(cfg, sort_keys=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["sft", "rft"], required=True, help="Gate C winner")
    ap.add_argument("--base", choices=list(BASES), required=True, help="Gate B winner")
    ap.add_argument("--style", choices=["raw", "inline"], required=True, help="Gate A winner")
    ap.add_argument("--data", choices=["mix", "ds"], default="mix", help="Gate D: data arm of the final recipe (nonumpy/sizematched/seed)")
    ap.add_argument("--run", nargs="+", choices=list(RUNS), default=[], help="schedule rows R5 R6 R10 R11")
    ap.add_argument("--arm", nargs="+", choices=list(ARMS), default=[])
    ap.add_argument("--seed", type=int, default=None, help="seed (default 42); R8/R9 use 1 and 2 with --arm seed")
    ap.add_argument("--out", type=Path, default=ROOT / "configs")
    ap.add_argument("--configs_dir", type=Path, default=ROOT / "configs")
    ap.add_argument("--print", dest="print_only", action="store_true", help="print instead of writing files")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--allow_unpatched", action="store_true", help="write configs even if the needed patches are not applied (staging)")
    a = ap.parse_args(argv)
    arms = list(dict.fromkeys([x for r in a.run for x in RUNS[r]] + a.arm))
    if not arms:
        ap.error("give --run and/or --arm")
    mix_path = source_config_path(a.method, a.base, a.style, a.configs_dir)
    mix = yaml.safe_load(mix_path.read_text(encoding="utf-8"))
    applied = patches_applied()
    for arm in arms:
        cfg = derive(mix, arm, a.method, a.base, a.style, a.data, a.seed)
        missing = [p for p in needs_patch(cfg) if not applied[p]]
        if missing and not a.allow_unpatched:
            print(f"[{arm}] needs unapplied patch(es), apply in order: {', '.join(missing)} (or --allow_unpatched to stage)", file=sys.stderr)
            return 2
        text = render(cfg, arm, mix_path)
        if a.print_only:
            print(f"--- {cfg['run_name']}.yaml\n{text}")
            continue
        path = a.out / f"{cfg['run_name']}.yaml"
        if path.exists() and not a.force:
            print(f"{path} exists (use --force)", file=sys.stderr)
            return 2
        a.out.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
