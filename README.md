# ModelQuant

**QLoRA fine-tuning of a 3B code model for data-science code generation, with an evaluation protocol built not to fool itself.**

A 3B model fine-tuned on ~1,100 examples on one 8 GB consumer GPU goes from **37.6% to 44.7% pass@1** on held-out
[DS-1000](https://github.com/xlang-ai/DS-1000) problems (mean of 3 seeds, every seed significant at p < 0.002).
Getting there honestly took most of the work. The first evaluation harness rejected 557 of 1000 *correct* reference
solutions, the first split leaked, and a large part of the early "gain" was the model copying a formatting quirk of the annotators.
This README covers what worked, what didn't, and how each claim was checked.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pass_at_1_dark.png">
  <img alt="DS-1000 fold-B pass@1 with 95% CIs: Qwen2.5-3B-Instruct 29.3%, Coder-3B 37.6%, final fine-tuned recipe 43.8-45.8% over three seeds" src="docs/pass_at_1.png">
</picture>

## At a glance

| | |
|---|---|
| **Result** | Qwen2.5-Coder-3B-Instruct, fine-tuned: **44.7 ± 1.0%** pass@1 on 498 held-out DS-1000 problems (3 seeds) vs **37.6%** untuned, **+7.2 pp** |
| **Cost** | HumanEval+ drops **7.9 pp** in every seed. MBPP+ is flat. Generated tokens drop 41% (26.7 vs 45.3 per answer) |
| **Prompting baseline** | 3-shot and BM25-retrieved 3-shot prompting give **no gain** (28.7-29.7% vs 29.3%, p > 0.8) |
| **Speed** | Prompt-lookup speculative decoding: **1.38×** faster, output identical up to bf16 near-ties. Small draft models are *slower* at this scale (see below) |
| **Hardware** | One RTX 3070 (8 GB), Windows. QLoRA via [Unsloth](https://github.com/unslothai/unsloth), about 1.5 h per run including all evaluations |

## How the evaluation is protected

| Safeguard | Why it's there |
|---|---|
| **Harness validated on all 1000 reference solutions** | The first harness passed only 443/1000 *correct* answers: wrong subprocess interpreter, flattened indentation, a cut-off `return`. Every model score was capped. Now 1000/1000 pass (`scripts/check_references.py`) |
| **Family-grouped 2-fold split** | DS-1000 problems come in families of perturbed variants. The original index split put siblings in train and test. Folds are now grouped by family and frozen (`splits/`). Train on fold A, test on fold B (498 problems, all 7 libraries) |
| **Frozen validation subset** | 112 problems carved out of fold A for epoch and design decisions, so fold B is never tuned on |
| **Pinned execution environment** | Tests run in a separate Python 3.10 env with the official DS-1000 library versions, recorded in every result file |
| **Versioned harness** | Results are only compared across identical split, harness version and execution env. Anything else is excluded from reports automatically |
| **Paired statistics** | Wilson 95% CIs, exact McNemar tests on per-problem discordant pairs, paired bootstrap CIs on differences (`modelquant/stats.py`) |
| **Decontamination** | Generic training rows overlapping the eval folds (13-gram / long-line match, import lines excluded) are dropped |
| **General-coding guardrail** | HumanEval+ and MBPP+ (evalplus, sanitized), each fine-tune paired against its own base. A pooled drop with p < 0.05 raises a flag |
| **Pre-registered decision rules** | Each design choice (target format, base model, method, data mix) had a written decision rule, including its tie-breaker, fixed before the deciding run was trained |

## Results

DS-1000 fold B, 498 problems, greedy decoding, 16-bit weights. Differences are paired exact McNemar tests.

| Model | pass@1 | 95% CI | Solved | Avg tokens |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 29.3% | [25.5, 33.5] | 146 | 51.0 |
| ↳ + fixed 3-shot prompt | 29.7% | [25.9, 33.9] | 148 | 158.0 |
| ↳ + BM25-retrieved 3-shot | 28.7% | [24.9, 32.8] | 143 | 183.9 |
| ↳ SFT, raw reference targets (R1) | 36.1% | [32.0, 40.5] | 180 | 30.8 |
| ↳ SFT, inline targets (R2) | 39.0% | [34.8, 43.3] | 194 | 27.9 |
| Qwen2.5-Coder-3B-Instruct | 37.6% | [33.4, 41.9] | 187 | 45.3 |
| ↳ RFT on its own verified samples (R4) | 41.8% | [37.5, 46.1] | 208 | 30.8 |
| ↳ SFT, DS-1000 rows only (R5) | 44.6% | [40.3, 49.0] | 222 | 26.8 |
| ↳ SFT, DS-1000 rows ×3, equal steps (R5b) | 37.3% | [33.2, 41.7] | 186 | 32.2 |
| ↳ **final recipe**, seed 42 / 1 / 2 (R3 / R8 / R9) | **43.8 / 45.8 / 44.6%** | [39.5, 48.2] / [41.5, 50.2] / [40.3, 49.0] | 218 / 228 / 222 | 26.7 / 28.0 / 27.6 |

**Final recipe:** supervised fine-tuning on DS-1000 fold-A reference solutions (rewritten to *inline* form, see finding 3),
mixed with 737 decontaminated generic Python/data-science instruction rows, on Qwen2.5-Coder-3B-Instruct.
QLoRA r = 16, alpha = 16, all attention and MLP projections, response-only loss, 2 epochs, lr 1e-4 cosine,
effective batch 8. Config: [`configs/sft-mix-inline-c3b-s42.yaml`](configs/sft-mix-inline-c3b-s42.yaml).

Key paired contrasts:
- **Final recipe vs untuned Coder-3B:** +6.2 / +8.2 / +7.0 pp for the three seeds (p = 0.0015 / 2e-5 / 3e-4).
- **Coder-3B vs Qwen2.5-3B base** (both fine-tuned, inline targets): +4.8 pp (64 vs 40 discordant, p = 0.024).
- **RFT vs SFT:** 41.8 vs 43.8%, p = 0.31. No separation, and the pre-registered tie rule picked SFT.
- **DS-only vs mix:** 44.6 vs 43.8%, p = 0.64. A tie, but only at ~3× fewer steps; at equal steps DS-only collapses (see finding 6).
- **Seed spread:** 1.0 pp std, as large as the single-seed ties above. Those ties are consistent with noise.

General-coding guardrail (sanitized, paired against the untuned Coder-3B):

| Run | HumanEval+ (n = 164) | MBPP+ (n = 378) | Pooled (n = 542) |
|---|---|---|---|
| final recipe, seed 42 | −7.9 pp (p = 0.007) | −0.8 pp (p = 0.74) | −3.0 pp (p = 0.048) **flag** |
| final recipe, seed 1 | −7.9 pp (p = 0.007) | −0.3 pp (p = 1.00) | −2.6 pp (p = 0.10) |
| final recipe, seed 2 | −7.9 pp (p = 0.004) | −0.8 pp (p = 0.74) | −3.0 pp (p = 0.044) **flag** |
| RFT (R4) | −3.0 pp (p = 0.30) | −1.1 pp (p = 0.57) | −1.7 pp (p = 0.22) |

Full tables: [`BENCHMARK.md`](BENCHMARK.md) (DS-1000, per library, per perturbation type, latency),
[`eval_results/general/GENERAL.md`](eval_results/general/GENERAL.md) (guardrail), [`RUNS.md`](RUNS.md) (every run's config and outcome).

## Findings

**1. The harness was the biggest bug.** Before any model question, the harness scored only 443 of 1000 reference
solutions as correct. Every number from that period was capped. Rule since then: no score is trusted until the harness
passes the references.

**2. Untuned baselines first.** The first fine-tune (33.5%) looked like progress until untuned Qwen2.5-Coder-3B scored 37.6%.
"Fine-tuning helps" only means something against the strongest model you could have used without training.

**3. A big part of the early gain was format, not skill.** DS-1000 reference solutions for some libraries are wrapped
in a helper `def g(...)` that the prompt never asks for. The first fine-tune copied it into 132/145 Pandas answers, and
even into 40/110 Numpy answers, where no reference uses it. Gains landed on surface-level problem variants
(15.8 → 44.7%), not on the difficult rewrites (12.5 → 6.2%). Rewriting the training targets *inline* removed the wrapper
completely (0/498 answers) and added +2.8 pp (p = 0.087).

**4. Prompting does not reproduce the fine-tune.** Fixed 3-shot and BM25-retrieved same-library 3-shot prompts change
nothing at 3B (p > 0.8) at 3-4× the prompt length. An earlier 3-shot run that looked worse was itself an artifact:
26% of its answers hit the token cap. It was rerun with a longer budget.

**5. The gain transfers across libraries.** Removing all 85 Numpy rows from training leaves Numpy accuracy unchanged
(55/110 with and without them). Dropping 85 random non-Numpy rows instead doesn't change it either. This fits
finding 3: much of what the model learns is the answer format. Caveat: with 110 problems, effects below ~6-7 pp
are undetectable.

**6. Generic data works as a regulariser.** Training on DS-1000 rows only matched the mix (44.6%), but with ~3× fewer
steps. At an equal step budget (DS rows repeated 3×), training loss fell to 0.06 while validation loss rose from 0.62
to 1.05, and accuracy fell to the untuned level (37.3%, p = 0.002 vs the mix). The generic rows are what make ~280
steps on ~400 domain examples safe.

**7. RFT doesn't beat SFT here, but forgets less.** Rejection-sampling fine-tuning on the model's own verified
samples (k = 8, T = 0.8) only covers problems the model can already solve (211/390, Pandas 36%). It tied SFT on DS-1000
and showed a smaller, non-significant HumanEval+ drop (−3.0 vs −7.9 pp).

**8. The forgetting is real but mild.** HumanEval+ loses ~8 pp in every seed. Reading the lost problems: about 85% is
plain wrong logic in terser DS-1000-style code (shorter functions, fewer comments, dropped docstrings). None of it is a
scoring artifact. An earlier apparent MBPP+ drop *was* one: the model appended its own `assert` lines with wrong
expected values, and unsanitized scoring ran them.

**9. Validation subsets this small can't rank close runs.** On the 112-problem validation subset (SE ≈ 4.3 pp) the
base-model choice pointed the other way from the 498-problem fold B. The base-model decision was made with fold B
in view, which is disclosed under limitations.

**10. The 4-bit merge path is clean.** Merging a LoRA adapter trained on a 4-bit base back into 16-bit weights
reproduces bf16(W₀ + BA) bit-exactly in 71-89% of entries, and within 1 ulp everywhere else
(`scripts/check_merge.py`). Comparing merged-minus-base directly is useless, because bf16 rounding noise is the same
size as the delta.

## Side track: speculative decoding

A from-scratch greedy draft-and-verify loop with KV-cache rollback (`modelquant/spec_decode.py`). It logs acceptance,
tokens per target pass and latency per problem.

| Draft (k = 8 unless noted), target = final recipe | Acceptance | Speed-up vs plain greedy (50 problems, 95% CI) |
|---|---|---|
| **Prompt lookup** (copy n-grams from the prompt) | 0.15 | **1.38×** [1.24, 1.55] |
| Qwen2.5-0.5B-Instruct, k = 2 | 0.79 | 0.93× [0.88, 0.97] |
| Qwen2.5-1.5B-Instruct (4-bit), k = 2 | 0.77 | 0.78× [0.74, 0.82] |

A 0.5B draft is accepted 79% of the time and still makes generation *slower*. A fitted cost model (on the base-model
target) shows each draft step costs ~20-25 ms, about half a 3B verify pass, where memory bandwidth alone would predict ~15%. At batch size 1
these forward passes are dominated by per-layer kernel-launch overhead, and the 0.5B model still has 24 layers to the
3B's 36. Prompt lookup costs nothing per proposal, so even 15% acceptance is a net win. DS-1000 answers reuse
identifiers from the prompt constantly.

In the full-fold correctness check (all 498 problems, an earlier fine-tune as target, 0.5B draft), speculative and
plain greedy outputs differ on 53. The divergence is deterministic (same 53
on a rerun) and comes from Unsloth's single-token decode kernel versus the multi-token verify pass in bf16. It
doesn't change pass@1 (4 vs 8 solved among the 53, p = 0.125).

## Reproduce

```powershell
py -3.11 -m venv .venv;      .venv\Scripts\python -m pip install -r requirements-train.txt   # training + generation
py -3.10 -m venv .venv-exec; .venv-exec\Scripts\python -m pip install -r requirements-exec.txt  # pinned DS-1000 test env

python -m pytest                                                     # CPU unit tests
python scripts/check_references.py                                   # harness check: expect 1000/1000
python eval_ds1000.py --model unsloth/Qwen2.5-Coder-3B-Instruct      # base model first (fold B)
python train.py configs/sft-mix-inline-c3b-s42.yaml --eval           # train, merge, eval on fold B + general samples
.\scripts\score_general_docker.ps1 eval_results/general/sft-mix-inline-c3b-s42   # HumanEval+/MBPP+ (needs Docker)
python eval_general.py --report                                      # guardrail tables
python eval_ds1000.py --generate_report                              # BENCHMARK.md
```

Only LoRA adapters are kept. Merged weights are rebuilt on demand and checked byte-for-byte against a stored sha256
(`scripts/rebuild_merged.py`). Every result JSON records the git commit, library versions, harness version and
execution environment.

## Limitations

- **Scale and scope:** 3B models, one benchmark family (Python data science), greedy decoding.
- **Seeds:** only the final recipe has 3 seeds. Every ablation arm is a single seed, and the 1.0 pp seed spread is
  itself estimated from n = 3.
- **One split direction:** trained on fold A, tested on fold B. The reverse direction, for a pooled 1000-problem number,
  is not done yet.
- **Base-model choice:** the switch to Coder-3B was made after seeing fold B, because the validation subset was
  inconclusive (finding 9). The written validation-first rule was bypassed there.
- **Not isolated:** early fine-tunes of Coder-3B (before the harness and target fixes) lost accuracy. Which fix made
  the difference (response-only loss, inline targets, decontamination, clean merge) is not separated.
- **Many tests, no multiple-comparison correction.** The HumanEval+ p-values come from correlated runs.

## Next

- Reproduce the final recipe on Kaggle GPUs, then train on fold B / test on fold A for a pooled 1000-problem headline.
- BigCodeBench as a second, harder benchmark.
- **End goal:** quantize the final model (AWQ / GPTQ / GGUF) and measure accuracy, latency and the guardrail per precision.
- Scale the pipeline to a larger model.

## Repository layout

```
modelquant/          library code
  ds1000_common.py   prompts, target formats, answer extraction: one source of truth for training AND eval
  splits.py          frozen family-grouped folds          stats.py      CIs, McNemar, bootstrap, protocol keys
  train_data.py      data sources, decontamination         spec_decode.py speculative-decoding loop
train.py, configs/   YAML-driven QLoRA SFT / RFT runs
eval_ds1000.py       DS-1000 accuracy + latency, BENCHMARK.md
eval_general.py      HumanEval+ / MBPP+ guardrail
scripts/             harness checks, RFT sampling, ablation configs, analyses, figures
splits/              frozen split files (never regenerated)
eval_results/        every result JSON (raw model outputs included), guardrail and speculative-decoding results
runs/                per-run config, data counts, loss curves, validation curves, merged-model fingerprints
tests/               CPU test suite (runs in CI)
archive/             superseded early scripts, kept for history
```
