"""P2.8: scripts/val_curve.py collection and verdict (no GPU)."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("val_curve", Path(__file__).resolve().parent.parent / "scripts" / "val_curve.py")
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)


def _res(passed, total=112, toks=100.0):
    return {"summary": {"passed_count": passed, "total_count": total, "pass_at_1_pct": round(passed / total * 100, 2),
                        "avg_generated_tokens": toks, "natural_stop_rate_pct": 99.0},
            "passed_problems": list(range(passed)), "metadata": {"harness_version": "x"}}


def test_collect_and_verdict(tmp_path):
    for k, p in ((0, 30), (1, 38), (2, 40)):
        (tmp_path / f"r-ep{k}_latest.json").write_text(json.dumps(_res(p)), encoding="utf-8")
    log = [{"epoch": 1.0, "step": 70, "eval_loss": 0.9}, {"epoch": 2.0, "step": 140, "eval_loss": 0.8}, {"loss": 1.0}]
    curve = vc.collect("r", tmp_path, log)
    assert [p["epoch"] for p in curve["val_pass"]] == [0, 1, 2]
    assert len(curve["eval_loss"]) == 2
    assert "differences within noise" in vc.verdict(curve)
    vc.write_outputs(curve, tmp_path / "out")
    assert (tmp_path / "out" / "val_curve.json").exists() and (tmp_path / "out" / "val_curve.md").exists()


def test_verdict_flags_overfit():
    mk = lambda e, p: {"epoch": e, "passed": p, "total": 112, "pass_at_1_pct": p / 112 * 100}  # noqa: E731
    curve = {"val_pass": [mk(1, 55), mk(2, 35)], "eval_loss": [{"epoch": 1, "eval_loss": 0.8}, {"epoch": 2, "eval_loss": 1.0}]}
    v = vc.verdict(curve)
    assert "overfitting" in v and "over-trained" in v


def test_epoch_checkpoints_sorted(tmp_path):
    for n in ("checkpoint-140", "checkpoint-70", "other"):
        (tmp_path / n).mkdir()
    assert [p.name for p in vc.epoch_checkpoints(tmp_path)] == ["checkpoint-70", "checkpoint-140"]
