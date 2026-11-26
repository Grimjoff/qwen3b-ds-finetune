"""scripts/runs_table.py: cross-run table on tiny synthetic run dirs (no GPU)."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("runs_table", Path(__file__).resolve().parent.parent / "scripts" / "runs_table.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def _w(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")


def _general(root, tag, he_pass):
    tasks = {f"HumanEval/{i}": [i in he_pass, i in he_pass] for i in range(10)}
    _w(root / "general" / tag / "results.json", {"tag": tag, "results": {"humaneval": {"n": 10, "tasks": tasks}}})


def _ev(root, tag, passed):
    _w(root / f"{tag}_latest.json", {"summary": {"passed_count": passed, "total_count": 20, "pass_at_1_pct": passed * 5.0,
                                                  "avg_generated_tokens": 30.0},
                                     "per_library": {"Pandas": {"passed": passed, "total": 20, "pass_rate_pct": passed * 5.0}}})


def test_table(tmp_path):
    runs, res = tmp_path / "runs", tmp_path / "eval_results"
    _ev(res, "Qwen2.5-3B-Instruct", 6)
    _general(res, "Qwen2.5-3B-Instruct", {0, 1, 2})
    _general(res, "r1", {0, 1})
    _ev(res, "r1", 10)
    _w(runs / "r1" / "config.yaml",
       "run_name: r1\nbase_model: unsloth/Qwen2.5-3B-Instruct\nseed: 7\ndata:\n  sources: [rft, x]\n  target_style: inline\n"
       "  rft_path: rft_data/k/rft_train.jsonl\n  validation: true\nlora: {r: 16, alpha: 32}\ntrain: {lr: 0.0001, epochs: 2}\n")
    _w(runs / "r1" / "meta.json", {"git_commit": "abcdef1234567+dirty", "data_counts": {"rft": 5, "_dropped_contaminated": 1},
                                   "total_rows": 5, "validation_rows": 1})
    _w(runs / "r1" / "loss_log.json", [{"loss": 0.9, "step": 10}, {"eval_loss": 0.8, "step": 10}, {"loss": 0.5, "step": 20},
                                       {"eval_loss": 0.7, "step": 20}, {"train_loss": 0.6, "step": 20}])
    _w(runs / "r1" / "val_curve.json", {"val_pass": [{"epoch": 0, "pass_at_1_pct": 20.0}, {"epoch": 1, "pass_at_1_pct": 25.5}]})
    _w(tmp_path / "rft_data" / "k" / "rft_build_stats.json", {"rows_by_library": {"Pandas": 3}, "cap": 3, "selected_rows": 3})
    _w(runs / "dry" / "config.yaml", "run_name: dry\n")  # dry-run only: skipped
    _w(runs / "_logs" / "x.log", "x")
    _w(runs / "r2" / "loss_log.json", [{"loss": 1.0, "step": 5}])  # in progress: no eval, no meta

    text = rt.build(runs, res, tmp_path)
    assert "dry" not in text and "_logs" not in text
    assert "| r1 | Qwen2.5-3B-Instruct | rft+x | inline | 16/32 | 0.0001 | 2 | 7 | True | rft 5 | 5 (1) | abcdef1+dirty |" in text
    assert "| r1 | 20 | 0.500 | 0.700 / 0.700 | 20.0/25.5 | 50.0% | 10/20 |" in text
    assert "Pandas 3 (cap 3, 3 rows)" in text
    # r1 lost task 2 vs base: -10 pp pooled
    assert "-10.0 pp" in text
    r2 = [l for l in text.splitlines() if l.startswith("| r2 | 5 |")]
    assert r2 and rt.DASH in r2[0]


def test_missing_dir(tmp_path):
    assert "# Runs" in rt.build(tmp_path / "nope", tmp_path / "nores", tmp_path)
