"""
Run the full pipeline on unseen events and unseen stories, then collect the results.

    python scripts/run_unseen_experiments.py                 # everything
    python scripts/run_unseen_experiments.py --only event    # event split only (about an hour)
    python scripts/run_unseen_experiments.py --dry-run       # print the commands

Order: the event-separated split of Twitter16 and Twitter15 first (one test
fold each), then the story-held-out folds of Twitter16, Twitter15 and PHEME
(five folds each; PHEME takes longest).  Per dataset it trains the lexical,
RoBERTa (text_long) and BiGCN (graph) branches, the two stacks (lexical +
text, and the full pipeline) and writes the comparison.

Every step resumes: if the machine stops, run the same command again.
At the end, send back the folder printed on the last line.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = {
    "event": ("twitter16", "twitter15"),
    "story": ("twitter16", "twitter15", "pheme"),
}


def steps(split: str, dataset: str, ckpt_root: str):
    base = [sys.executable, "-m", "src.run_cv", "--split", split]
    root = ["--ckpt-root", ckpt_root]
    yield base + ["train", "--dataset", dataset, "--arm", "lexical"] + root
    yield base + ["train", "--dataset", dataset, "--arm", "text_long", "--light"] + root
    yield base + ["train", "--dataset", dataset, "--arm", "graph"] + root
    yield base + ["stack", "--dataset", dataset, "--members", "lexical", "text_long", "--tag", "text"] + root
    yield base + ["stack", "--dataset", dataset, "--members", "lexical", "text_long", "graph", "--tag", "full"] + root
    yield base + ["compare", "--dataset", dataset] + root


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=tuple(PLAN), help="run one split only")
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
    with open(log_path, "a", encoding="utf-8") as log:
        for split in splits:
            for dataset in PLAN[split]:
                for cmd in steps(split, dataset, args.ckpt_root):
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

    if args.dry_run:
        return 0
    for f in sorted((ROOT / "results" / "cv").glob("*_comparison_*.json")):
        shutil.copy2(f, out / f.name)
    print(f"\nDone. Send back this folder: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
