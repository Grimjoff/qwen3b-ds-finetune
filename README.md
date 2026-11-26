# ModelQuant: QLoRA fine-tuning of a 3B code model on DS-1000, with an evaluation protocol that tries not to fool itself

> **Status (2026-11-26): work in progress.** Sections marked `TODO (after ...)` wait for results that are not in yet
> (Gate D is decided: mix). Every number below is copied from a committed result file; nothing is extrapolated.

## Abstract

We fine-tune 3B instruction/code models with QLoRA on DS-1000 (data-science code generation) and ask how much of the gain
is real, using a frozen family-grouped 2-fold split, a harness validated on all 1000 reference solutions, paired exact tests
and a general-coding guardrail (sanitized HumanEval+/MBPP+). **Headline (final recipe, 3 seeds, fold B, 498 problems):**
Qwen2.5-Coder-3B-Instruct fine-tuned with our pipeline solves **44.7 +- 1.0%** (mean +- sample std over seeds 42/1/2: 43.8 / 45.8 / 44.6%) vs **37.5%** for the same
model without fine-tuning (mean +7.2 pp, each seed McNemar p < 0.002; seed-42 run R3: 43.8%, CI [39.5, 48.2], +6.2 pp, p = 0.0015) and **29.3%** for Qwen2.5-3B-Instruct (+15.4 pp on the mean). Few-shot and
retrieved few-shot prompting give no gain (28.7-29.7%). Costs: generated tokens drop by 41% vs the Coder base (avg 26.7 vs 45.3), but HumanEval+ drops
7.9 pp in all three seeds (p = 0.004-0.007) and the pooled sanitized guardrail is -2.6 to -3.0 pp (flagged, p < 0.05, in two of three seeds). Much of the early gain was a *style* effect
(copying the annotators' `def g` wrapper), found by per-problem analysis and removed by rewriting the training targets.
Final recipe: `sft-mix-inline-c3b` (SFT on references, inline targets, DS-1000 + generic mix, Coder-3B base). The pooled 2-fold number: `TODO (P1.8)`.

## Motivation

Small-scale SFT on ~500 domain examples easily produces a number that looks good and means little: leaky splits, a harness that
fails correct code, baselines that were never run, one lucky seed. This project is as much about the protocol as about the model:
every claim has a paired test, every harness change is versioned, and negative results are kept (`FINDINGS.md`).
End goal (not started): quantize the best model and measure the accuracy/latency trade-off (Phase 5).

## Setup

| Item | Value |
|---|---|
| Models | `Qwen2.5-3B-Instruct` (q3b), `Qwen2.5-Coder-3B-Instruct` (c3b, Gate B choice) |
| Training | QLoRA via Unsloth, 4-bit NF4 base, LoRA r = 16, alpha = 16, all attention + MLP projections, response-only loss, 2 epochs, lr 1e-4 cosine, effective batch 8, seed 42 (`modelquant/train_config.py`, `configs/*.yaml`) |
| Training data | DS-1000 fold A (390 problems after holding out a frozen 112-problem validation subset) + curated generic code rows (737 after 13-gram decontamination against the eval folds) |
| Merge | adapter merged to 16-bit; the 4-bit merge path was checked to be clean (`FINDINGS.md` 2026-11-24) |
| Eval | greedy, `max_new_tokens=256`, 16-bit weights, DS-1000 fold B (498 problems, all 7 libraries) |
| Hardware | one RTX 3070 8 GB, Windows. Later stages move to Kaggle GPUs |

Target styles: `raw` = DS-1000 reference solution as is, `inline` = the `def g` wrapper unwrapped (Gate A). Run names follow
`<method>-<data>-<targets>-<base>-s<seed>`.

## Evaluation protocol

| Safeguard | What / why | Where |
|---|---|---|
| Family-grouped 2-fold split | DS-1000 problems come in perturbation families; the old index split leaked a sibling and was Pandas-only. Train on A, test on B | `splits/ds1000_grouped_2fold.json`, `modelquant/splits.py` |
| Frozen validation subset | 112 problems carved out of fold A for epoch/gate decisions, so fold B is not tuned on | `splits/ds1000_val_from_A.json` |
| Harness validation | all **1000/1000** DS-1000 reference solutions pass (the first harness passed 443/1000: wrong interpreter, indentation, truncated `return`) | `eval_results/reference_check.json`, `scripts/check_references.py` |
| Pinned execution env | tests run in `.venv-exec` (Python 3.10, official DS-1000 library versions), versions stored in each result JSON | `requirements-exec.txt` |
| Versioned harness | runs are compared only with equal split, `HARNESS_VERSION` (`2026-11-18-p0`) and exec env | `modelquant/stats.py` |
| Statistics | Wilson 95% CIs; paired exact McNemar and paired bootstrap against the base, no multiple-comparison correction (stated in the report) | `BENCHMARK.md` |
| Decontamination | generic training rows overlapping eval folds dropped (13-gram / long-line, imports excluded) | `scripts/check_contamination.py` |
| General-coding guardrail | HumanEval+ and MBPP+ with `evalplus.sanitize`, paired against each model's *own* base; flag = pooled drop with p < 0.05. Raw scores are reported separately | `eval_results/general/GENERAL.md` |
| Pre-registered gates | A (target style), B (base model), C (RFT vs SFT, tie-breaker fixed before R4 was trained), D (data mix) are written down in `TASKS.md` before the runs | `TASKS.md` Roadmap |

## Results so far

### DS-1000 fold B (498 problems, harness `2026-11-18-p0`, greedy, 16-bit)

| Model | Pass@1 | 95% CI (Wilson) | Solved | vs Qwen2.5-3B-Instruct (pp [95% CI], McNemar p) | Avg gen. tokens |
|---|---|---|---|---|---|
| `Qwen2.5-3B-Instruct` (base) | 29.3% | [25.5, 33.5] | 146/498 | - | 51.0 |
| + fixed 3-shot (1024 tokens) | 29.7% | [25.9, 33.9] | 148/498 | +0.4 [-3.4, +4.2], p = 0.919 | 158.0 |
| + BM25 retrieved 3-shot | 28.7% | [24.9, 32.8] | 143/498 | -0.6 [-4.8, +3.6], p = 0.853 | 183.9 |
| `Instruct_Aligned` (legacy script, superseded by R1) | 33.5% | [29.5, 37.8] | 167/498 | +4.2 [-0.2, +8.6], p = 0.073 | 29.9 |
| R1 `sft-mix-raw-q3b-s42` | 36.1% | [32.0, 40.5] | 180/498 | +6.8 [+2.2, +11.2], p = 0.004 | 30.8 |
| R2 `sft-mix-inline-q3b-s42` | 39.0% | [34.8, 43.3] | 194/498 | +9.6 [+5.2, +14.1], p < 0.001 | 27.9 |
| `Qwen2.5-Coder-3B-Instruct` (no fine-tune) | 37.5% | [33.4, 41.9] | 187/498 | +8.2 [+4.2, +12.2], p < 0.001 | 45.3 |
| R3 `sft-mix-inline-c3b-s42` | **43.8%** | [39.5, 48.2] | 218/498 | +14.5 [+10.0, +18.9], p < 0.001 | 26.7 |
| R8 `sft-mix-inline-c3b-s1` (seed 1 of R3's recipe) | 45.8% | [41.5, 50.2] | 228/498 | +16.5 [+12.0, +20.9], p < 0.001 | 28.0 |
| R9 `sft-mix-inline-c3b-s2` (seed 2 of R3's recipe) | 44.6% | [40.3, 49.0] | 222/498 | +15.3 [+10.8, +19.5], p < 0.001 | 27.6 |
| R4 `rft-mix-c3b-s42` | 41.8% | [37.5, 46.1] | 208/498 | +12.4 [+8.2, +16.7], p < 0.001 | 30.8 |
| R5 `sft-ds-inline-c3b-s42` (DS-1000 rows only, ~3x fewer steps) | 44.6% | [40.3, 49.0] | 222/498 | +15.3 [+10.8, +19.7], p < 0.001 | 26.8 |
| R5b `sft-dsonlyx3-inline-c3b-s42` (DS rows x3, no generic, equal steps; overfits) | 37.3% | [33.2, 41.7] | 186/498 | +8.0 [+3.4, +12.7], p = 0.001 | 32.2 |

Seeds of the final recipe (R3/R8/R9): 43.8 / 45.8 / 44.6%, **mean 44.7%, sample std 1.0 pp**; vs Coder no-fine-tune R3 30 vs 61 discordant (p = 0.0015), R8 25 vs 66 (p = 2.0e-5), R9 27 vs 62 (p = 0.00027), mean +7.2 pp. The ~1 pp seed std is the size of the single-seed ties at Gates C/D.
Paired contrasts that carry the story (`BENCHMARK.md`, `FINDINGS.md`): R3 vs Coder no-fine-tune +6.2 pp [+2.4, +10.0] (61 vs 30 discordant, p = 0.0015); R4 vs Coder no-fine-tune +4.2 pp [+1.4, +7.0] (37 vs 16, p = 0.0055);
R5 (DS-only) vs R3 (mix) +0.8 pp [-1.8, +3.4] (23 vs 19, p = 0.64, tie); R5 vs Coder no-fine-tune +7.0 pp (61 vs 26, p = 0.0002);
R5b (DS x3, equal steps) vs R3 (mix) -6.4 pp [-10.4, -2.4] (36 vs 68, p = 0.0022): Gate D = mix, R5b vs Coder no-fine-tune 58 vs 59, p = 1.0;
R3 vs R2 +4.8 pp (64 vs 40, p = 0.024); R2 vs R1 (inline vs raw targets) +2.8 pp (36 vs 22, p = 0.087, not significant);
Coder no-fine-tune vs `Instruct_Aligned` +4.0 pp (p = 0.088). Source: `eval_results/*_latest.json`, `BENCHMARK.md`.
Headline plot (pass@1 with CI vs generated tokens / latency): `TODO (P4.1 follow-up, after R4/Gate D)`.

### General-coding guardrail (sanitized, paired vs own base; HE+ n = 164, MBPP+ n = 378, pooled n = 542)

| Run (vs its base) | HumanEval+ | MBPP+ | Pooled |
|---|---|---|---|
| `Instruct_Aligned` vs q3b | -7.3 pp (p = 0.065) | +3.7 pp (p = 0.114) | +0.4 pp (p = 0.922) |
| R1 vs q3b | -9.8 pp (p = 0.009) | +0.8 pp (p = 0.813) | -2.4 pp (p = 0.241) |
| R2 vs q3b | -8.5 pp (p = 0.029) | +1.3 pp (p = 0.620) | -1.7 pp (p = 0.426) |
| R3 vs Coder | -7.9 pp (p = 0.007) | -0.8 pp (p = 0.743) | -3.0 pp (p = 0.048) **FLAG** |
| R4 vs Coder | -3.0 pp (p = 0.302) | -1.1 pp (p = 0.572) | -1.7 pp (p = 0.222) |
| R5 vs Coder | -7.3 pp (p = 0.023) | -0.5 pp (p = 0.86) | -2.6 pp (p = 0.081) |
| R8 (seed 1) vs Coder | -7.9 pp (p = 0.007) | -0.3 pp (p = 1.000) | -2.6 pp (p = 0.103) |
| R9 (seed 2) vs Coder | -7.9 pp (p = 0.004) | -0.8 pp (p = 0.743) | -3.0 pp (p = 0.044) **FLAG** |

Reference: Coder-3B beats q3b on sanitized pooled by +4.2 pp (p = 0.042). Source: `eval_results/general/GENERAL.md`.

## Findings and pitfalls (details and evidence: `FINDINGS.md`)

| # | What happened | Evidence | Lesson |
|---|---|---|---|
| 1 | **The harness capped every model.** Only 443/1000 reference solutions passed (wrong subprocess interpreter, indentation flattening, cut `return`) | now 1000/1000 | validate the harness on references before trusting any score |
| 2 | **The index split leaked** and was Pandas-only | replaced by family-grouped folds | split by problem family |
| 3 | **The first fine-tune copied the annotators' `def g` wrapper** (132/145 Pandas outputs, also 40/110 Numpy where no reference uses it); answers with the wrapper solved 31 vs the base's 55 on the same problems | the gain was format: Surface 15.8 -> 44.7%, Difficult-Rewrite 12.5 -> 6.2% | SFT on ~500 examples learns surface style, not only skill |
| 4 | **Unwrapping the targets (`inline`) removes the wrapper** (0/498 outputs; R1 had Pandas 131/145) and gains +2.8 pp | R2 vs R1, p = 0.087 | style copying is causal; the gain is in the expected direction but not significant on one seed |
| 5 | **The MBPP "regression" was a harness artifact.** The fine-tune appended self-written `assert`s with wrong expected values; unsanitized scoring ran them (raw pooled -5.9 pp, p = 0.006 vs sanitized +0.4 pp, p = 0.92) | stripping asserts rescued 55/149 Aligned vs 3/120 base MBPP failures | sanitize like evalplus does; report raw and sanitized separately |
| 6 | **Few-shot gives nothing at 3B**, even retrieved same-library shots, at 2.7-3.6x prompt tokens. An earlier 3-shot run was a truncation artifact (131/498 hit the 256-token cap) and was redone with 1024 tokens | 29.7% / 28.7% vs 29.3%, p > 0.8 | an invalid baseline is worse than none |
| 7 | **The obvious baseline beat the fine-tune:** Coder-3B with no training (37.5%) > `Instruct_Aligned` (33.5%) | p = 0.088 | "fine-tuning helps" needs the strongest untuned baseline |
| 8 | **Coder history.** Coder-3B was the original base; early fine-tunes of it lost accuracy and the project moved to q3b (user's recollection, old weights no longer exist). With the fixed pipeline it gains +6.2 pp. Which fix mattered (response-only loss, inline targets, decontamination, clean merge) is **not** isolated | R3 vs Coder, p = 0.0015 | do not read R3 as proof of any single component |
| 9 | **Gate B: validation and fold B disagree.** Validation (112 problems) q3b 32.1% vs c3b 27.7% (p = 0.36); fold B c3b 43.8% vs q3b 39.0% (p = 0.024) | 112 problems give SE ~4.3 pp, too small to rank two close runs | the rule was bypassed by the user's decision, disclosed under Limitations |
| 10 | **HumanEval+ drops 8-10 pp in all three fine-tunes**, MBPP+ flat. Analysis of lost problems (R1/R2/R3 lost 25/25/17, gained 9/11/4): about 85% plain wrong logic, no sanitizer, syntax or truncation cause; shorter code, fewer comments, docstring dropped in 22-34% of q3b outputs | `FINDINGS.md` 2026-11-26, `scripts/he_flip_analysis.py` | a mild real regression tied to terser DS-1000-style code; the pooled test hides it because MBPP+ is larger |
| 11 | **Contamination check:** the naive line rule flagged 16% of generic rows, all `from sklearn ... import` boilerplate; excluding imports leaves 6 rows | `scripts/check_contamination.py` | overlap metrics on code need an import exclusion |
| 12 | **Merge check:** a rank test of `merged - base` is useless (bf16 rounding noise is the size of the delta); compare against `bf16(W0 + B@A)` instead | `scripts/check_merge.py` | the 4-bit merge adds no NF4 error |
| 13 | **Windows PowerShell 5.1** turns any native stderr line (e.g. a Docker warning) into a terminating error under `$ErrorActionPreference = "Stop"` | `scripts/score_general_docker.ps1` | check `$LASTEXITCODE` instead |

## Ongoing work

| Stage | Status |
|---|---|
| Stage 4, **R4 RFT** (`rft-mix-c3b-s42`): train on c3b's own verified samples (k = 8, T = 0.8, fold A; pass@8 54.1%, 211/390 problems covered; 390-row set, cap 3 per problem) | done (2026-11-26). **Gate C rule (pre-registered 2026-11-26, before R4):** RFT wins only if fold B is significant (McNemar p < 0.05) and validation agrees; otherwise the sanitized pooled guardrail decides (significantly smaller drop wins); otherwise SFT on references. Result: R4 41.8% vs R3 43.8% (R4-only 35 / R3-only 45, p = 0.31), no separation; guardrail R4 vs R3 pooled p = 0.35, not significant; **Gate C = SFT on references** (tie rule). |
| Stage 5, data mix (R5, Gate D), then seeds 1 and 2 of the final recipe | R5 (DS-only) done 2026-11-26: 44.6% vs mix 43.8%, p = 0.64 (tie), guardrail not separated, R6 skipped. R5b equal-steps control (DS x3, no generic) 37.3%, p = 0.0022 vs the mix, eval loss rises from epoch 0.5 (overfitting). **Gate D decided: mix; final recipe = R3.** Seeds 1 and 2 (R8/R9) done 2026-11-26: 45.8% and 44.6%; mean +- std over 3 seeds 44.7 +- 1.0%, HE+ -7.9 pp in every seed |
| Stage 6 (P2.10 held-out Numpy, R10/R11): **done 2026-11-26.** Final recipe without any Numpy training rows (85 removed): 43.4% overall (216/498) vs 43.8% with them (p = 0.86); on the 110 Numpy problems held-out 55 = in-domain 55 (50.0%; base 48 = 43.6%), size-matched 52, wrapper rate 0%. The gain transfers to a library never trained on (format / cross-library). Caveat: on n = 110 even the in-domain gain is p = 0.118, so effects below ~6-7 pp are undetectable; single seed. Table: `eval_results/library_report_numpy.md` | done |
| Stage 7: Kaggle reproduction, 2-fold pooled 1000-problem headline (P1.8), BigCodeBench | not started |
| Phase 5: quantize the best model, report accuracy, latency and the guardrail per precision | not started (end goal) |
| Side track: speculative decoding (Phase 6) | P6.1/P6.2 done: prompt lookup is 1.38x faster on the final recipe (R3, subset n = 50), 0.5B/1.5B draft models are slower (0.47-0.97x, overhead-bound at batch 1); draft adaptation (P6.3) on hold |

## Reproduce

```powershell
py -3.11 -m venv .venv;      .venv\Scripts\python -m pip install -r requirements-train.txt   # training + generation
py -3.10 -m venv .venv-exec; .venv-exec\Scripts\python -m pip install -r requirements-exec.txt  # pinned DS-1000 test env
python -m pytest                                                     # unit tests (run from the repo root)
python scripts/check_references.py                                   # harness validation: expect 1000/1000
python eval_ds1000.py --help                                         # base model first; fold B; writes eval_results/*.json
python train.py configs/sft-mix-inline-c3b-s42.yaml --eval           # R3: train, merge, fold-B eval, general generation
python eval_general.py --sanitize eval_results/general/sft-mix-inline-c3b-s42
.\scripts\score_general_docker.ps1 eval_results/general/sft-mix-inline-c3b-s42   # Docker Desktop running
python eval_general.py --report                                      # paired guardrail tables -> eval_results/general/GENERAL.md
python eval_ds1000.py --generate_report                              # BENCHMARK.md
```

Evaluate the base model first (the report uses it for token deltas and paired tests). Exact flags per run: `TASKS.md`
(GPU handoff blocks). Weights go under `models/` (gitignored). Not yet verified from scratch on a second machine: `TODO (after Kaggle run R12)`.

## Limitations

- **One seed (42) per ablation arm, greedy decoding;** only the final recipe has 3 seeds (std 1.0 pp from n = 3, itself uncertain). Differences of a few problems are inside the CIs, and the Gate C/D ties are within seed noise.
- **3B scale, one dataset family.** DS-1000 is in-domain for training, Python data science only; no 7B or non-DS check yet.
- **One split direction so far** (train on A, test on B). The pooled 2-fold number needs a fold-B training run (P1.8).
- **Gate B was decided by the user after seeing fold B** (the validation subset was inconclusive). "c3b" was pre-registered as the
  expected outcome, but the written validation-first rule was bypassed. Independent confirmation: P1.8.
- **Many tests, no multiple-comparison correction;** the three HumanEval+ p-values are from correlated runs.
- **Ablations are incomplete:** which pipeline component fixed the Coder fine-tune is not isolated (finding 8); the early DS-1000 gain was largely format
  (Difficult-Rewrite did not improve for `Instruct_Aligned`, `BENCHMARK.md`); this is not re-checked for R3.
- **General coding is a guardrail, not a capability claim:** the HumanEval+ drop (-7.9 pp) reproduces in all three seeds; the pooled flag is borderline (2 of 3 seeds).
- **Harness:** 16-bit weights, `max_new_tokens=256`; results from other `HARNESS_VERSION`s are excluded from the report.

## Repository layout

```
modelquant/            library code (imported by the scripts below)
  ds1000_common.py     prompts, targets, extraction: single source of truth for train AND eval
  splits.py            frozen family-grouped DS-1000 folds (python -m modelquant.splits)
  stats.py             Wilson CI, McNemar, paired bootstrap, protocol key
eval_ds1000.py         DS-1000 accuracy / latency eval, BENCHMARK.md report
eval_general.py        HumanEval+/MBPP+ guardrail (evalplus; sanitize, score, report)
train.py + configs/    YAML-driven QLoRA SFT/RFT; old train_aligned/train_baseline are in archive/
prepare_data.py        builds processed_ml_dataset/ (generic training data)
inference.py           interactive demo
scripts/               one-off tools (check_references, check_contamination, check_merge, he_flip_analysis, rft_*, ...)
tests/                 pytest suite
splits/                frozen split files (never regenerate)
eval_results/          result JSONs, reference_check.json, general/ (HumanEval+/MBPP+)
archive/               deprecated code kept for history (not maintained)
models/                weights, gitignored
```

Detail docs: `BENCHMARK.md` (tables), `FINDINGS.md` (story and evidence), `TASKS.md` (plan, gates, log), `CHANGELOG.md` (harness fixes).
