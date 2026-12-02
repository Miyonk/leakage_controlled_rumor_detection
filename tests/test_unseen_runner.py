import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts" / "run_unseen_experiments.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def _comparison(acc, diff, p):
    return {"arms": {"lexical": {"pooled": {"accuracy": acc, "macro_f1": acc - 0.1}}},
            "pairs": {"stack_full_minus_lexical": {"accuracy_difference": diff, "mcnemar_p": p}}}


def test_summarize_over_seeds(tmp_path):
    for seed, acc, diff, p in [(42, 0.50, 0.10, 0.01), (43, 0.60, 0.00, 0.90)]:
        d = tmp_path / f"seed{seed}"
        d.mkdir()
        (d / "twitter16_4way_comparison_event.json").write_text(json.dumps(_comparison(acc, diff, p)))
    s = runner.summarize(tmp_path)
    res = s["results"]["twitter16_4way_event"]
    assert s["seeds"] == ["seed42", "seed43"]
    assert abs(res["arms"]["lexical"]["accuracy"]["mean"] - 55.0) < 1e-9
    assert abs(res["arms"]["lexical"]["accuracy"]["sd"] - 7.0710678) < 1e-6
    assert res["pairs"]["stack_full_minus_lexical"]["seeds_with_p_below_0.05"] == 1
    assert (tmp_path / "summary.txt").exists()


def test_seed_is_passed_to_training_only():
    cmds = list(runner.steps("event", "twitter16", "ck", seed=7))
    trains = [c for c in cmds if "train" in c]
    assert len(trains) == 3 and all(c[-2:] == ["--base-seed", "7"] for c in trains)
    assert all("--base-seed" not in c for c in cmds if "train" not in c)
    assert all("--base-seed" not in c for c in runner.steps("event", "twitter16", "ck"))
