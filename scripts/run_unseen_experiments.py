"""
Run the full pipeline on unseen events and unseen stories, then collect the results.

    python scripts/run_unseen_experiments.py                 # everything
    python scripts/run_unseen_experiments.py --only event    # event split only (a few minutes)
    python scripts/run_unseen_experiments.py --dry-run       # print the commands

    # event split repeated with five seeds, mean and spread in seeds_results/
    python scripts/run_unseen_experiments.py --only event --seeds 42 43 44 45 46 --out seeds_results

Order: the event-separated split of Twitter16 and Twitter15 first (one test
fold each), then the story-held-out folds of Twitter16, Twitter15 and PHEME
(five folds each; PHEME takes longest).  Per dataset it trains the lexical,
RoBERTa (text_long) and BiGCN (graph) branches, the two stacks (lexical +
text, and the full pipeline) and writes the comparison.

With --seeds, every seed gets its own checkpoints (<ckpt-root>/seed<S>) and its
comparisons are kept in <out>/seed<S>/; summary.txt and summary.json give the
mean and standard deviation over seeds.

Every step resumes: if the machine stops, run the same command again.
At the end, send back the folder printed on the last line.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "cv"
PLAN = {
    "event": ("twitter16", "twitter15"),
    "story": ("twitter16", "twitter15", "pheme"),
}


def steps(split: str, dataset: str, ckpt_root: str, seed: int | None = None):
    base = [sys.executable, "-m", "src.run_cv", "--split", split]
    root = ["--ckpt-root", ckpt_root]
    seed_arg = [] if seed is None else ["--base-seed", str(seed)]
    yield base + ["train", "--dataset", dataset, "--arm", "lexical"] + root + seed_arg
    yield base + ["train", "--dataset", dataset, "--arm", "text_long", "--light"] + root + seed_arg
    yield base + ["train", "--dataset", dataset, "--arm", "graph"] + root + seed_arg
    yield base + ["stack", "--dataset", dataset, "--members", "lexical", "text_long", "--tag", "text"] + root
    yield base + ["stack", "--dataset", dataset, "--members", "lexical", "text_long", "graph", "--tag", "full"] + root
    yield base + ["compare", "--dataset", dataset] + root


def summarize(out: Path) -> dict:
    """Mean and spread over the per-seed comparisons in ``out/seed*/``."""
    acc, f1, diff, sig = {}, {}, {}, {}
    seeds = sorted(p.name for p in out.glob("seed*") if p.is_dir())
    for f in sorted(out.glob("seed*/*_comparison_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        key = f.stem.replace("_comparison", "")
        for arm, v in d["arms"].items():
            acc.setdefault(key, {}).setdefault(arm, []).append(100 * v["pooled"]["accuracy"])
            f1.setdefault(key, {}).setdefault(arm, []).append(100 * v["pooled"]["macro_f1"])
        for pair, v in d.get("pairs", {}).items():
            diff.setdefault(key, {}).setdefault(pair, []).append(100 * v["accuracy_difference"])
            sig.setdefault(key, {}).setdefault(pair, []).append(v["mcnemar_p"] < 0.05)

    def stats(xs):
        return {"mean": statistics.mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
                "min": min(xs), "max": max(xs), "values": xs}

    summary = {"seeds": seeds, "results": {}}
    lines = [f"Seeds: {', '.join(seeds)}"]
    for key in sorted(acc):
        lines.append(f"\n--- {key}")
        res = summary["results"][key] = {"arms": {}, "pairs": {}}
        for arm, xs in acc[key].items():
            res["arms"][arm] = {"accuracy": stats(xs), "macro_f1": stats(f1[key][arm])}
            a, m = res["arms"][arm]["accuracy"], res["arms"][arm]["macro_f1"]
            lines.append(f"{arm:<11} acc {a['mean']:5.1f} +/- {a['sd']:.1f}  (min {a['min']:.1f}, max {a['max']:.1f})"
                         f"  macroF1 {m['mean']:5.1f} +/- {m['sd']:.1f}")
        for pair, xs in diff.get(key, {}).items():
            n_sig = sum(sig[key][pair])
            res["pairs"][pair] = {"difference": stats(xs), "seeds_with_p_below_0.05": n_sig}
            s = res["pairs"][pair]["difference"]
            lines.append(f"{pair:<28} {s['mean']:+5.1f} +/- {s['sd']:.1f} pts  p<0.05 in {n_sig}/{len(xs)} seeds")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=tuple(PLAN), help="run one split only")
    p.add_argument("--seeds", type=int, nargs="+", help="repeat with these base seeds and summarise mean and spread")
    p.add_argument("--ckpt-root", default=str(ROOT / "checkpoints" / "cv"))
    p.add_argument("--out", default=str(ROOT / "unseen_results"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run_log.txt"
    if not args.dry_run:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(f"GPU: {gpu or 'none - RoBERTa and BiGCN will be very slow on CPU'}", flush=True)

    splits = [args.only] if args.only else list(PLAN)
    runs = [(None, args.ckpt_root)] if not args.seeds else \
        [(s, str(Path(args.ckpt_root) / f"seed{s}")) for s in args.seeds]
    with open(log_path, "a", encoding="utf-8") as log:
        for seed, ckpt_root in runs:
            for split in splits:
                for dataset in PLAN[split]:
                    for cmd in steps(split, dataset, ckpt_root, seed):
                        shown = " ".join(cmd[1:])
                        print(f"\n=== {time.strftime('%H:%M:%S')}  {shown}", flush=True)
                        if args.dry_run:
                            continue
                        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {shown}\n")
                        log.flush()
                        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                text=True, encoding="utf-8", errors="replace")
                        for line in proc.stdout:
                            sys.stdout.write(line)
                            log.write(line)
                        if proc.wait() != 0:
                            log.flush()
                            print(f"\nFAILED (exit {proc.returncode}): {shown}\nSee {log_path}; fix it and run "
                                  "the same command again, finished steps are skipped.", flush=True)
                            return proc.returncode
                    if seed is not None and not args.dry_run:
                        # compare overwrites results/cv/ on every seed, so keep each seed's copy now
                        seed_out = out / f"seed{seed}"
                        seed_out.mkdir(exist_ok=True)
                        for f in RESULTS.glob(f"{dataset}_*_comparison_{split}.json"):
                            shutil.copy2(f, seed_out / f.name)

    if args.dry_run:
        return 0
    if args.seeds:
        summarize(out)
    else:
        for f in sorted(RESULTS.glob("*_comparison_*.json")):
            shutil.copy2(f, out / f.name)
    print(f"\nDone. Send back this folder: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
