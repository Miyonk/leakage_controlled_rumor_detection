"""
How much accuracy does pure story matching give, and how does it fall as the split gets stricter?

    python scripts/story_matching.py                   # all datasets and splits (CPU, a few minutes)
    python scripts/story_matching.py --datasets twitter16

For every dataset and split (random, grouped, story, event) it scores

* nearest neighbour: each test thread gets the label of the most similar
  training thread (cosine on the lexical branch's TF-IDF features, fitted on
  training rows).  It learns nothing beyond "which training thread does this
  look like", so its accuracy measures story matching directly;
* the lexical branch (TF-IDF + logistic regression, C chosen on validation),
  which on the existing splits reproduces the numbers of ``src.run_cv``.

The random split is stratified 5-fold without any grouping (seed 42), with the
same test / validation / train rotation as the other splits.  Writes
``results/story_matching/summary.json`` and prints a table.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cv import Folds, make_folds  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.encoder_preprocess import normalize_tweet  # noqa: E402
from src.evaluate import wilson_ci  # noqa: E402
from src.lexical import LexicalConfig, build_features, run_lexical, thread_bags  # noqa: E402
from src.propagation import load_graphs  # noqa: E402
from src.run_cv import DEFAULT_TASK, FOLD_VOCAB_DATASETS, _base_view  # noqa: E402

SPLITS = ("random", "grouped", "story", "event")
EVENT_DATASETS = ("twitter15", "twitter16")


def random_folds(dataset: str, labels) -> Folds:
    n = len(labels)
    fold_of_row = make_folds(labels, list(range(n)))  # one group per row = plain stratified k-fold
    return Folds(dataset, fold_of_row, list(range(n)), 5, "random-stratified-seed42", "random")


def nearest_neighbour(X, train, test, labels) -> list:
    """Label of the most cosine-similar training row, for every test row."""
    from sklearn.preprocessing import normalize

    Xn = normalize(X)
    sims = (Xn[test] @ Xn[train].T).toarray()
    y_train = np.array([labels[i] for i in train])
    return y_train[sims.argmax(1)].tolist()


def score(correct: int, n: int) -> dict:
    lo, hi = wilson_ci(correct, n)
    return {"n": n, "correct": correct, "accuracy": correct / n, "wilson_95": [lo, hi]}


def run(dataset: str, split: str, ckpt_root: Path) -> dict:
    task = DEFAULT_TASK[dataset]
    df = load_dataset(dataset)
    ids = df["tweet_id"].astype(str).tolist()
    base = _base_view(dataset, task, df)
    folds = random_folds(dataset, df["label"].astype(int).tolist()) if split == "random" \
        else Folds.load(dataset, ids, split=split)
    folds.check_no_group_leak()
    variant = "fullvocab" if dataset in FOLD_VOCAB_DATASETS else None
    graphs, meta = load_graphs(dataset, ids, variant=variant)
    bags = thread_bags(graphs)
    texts = [normalize_tweet(t) for t in df["raw_text"].astype(str).tolist()]
    cfg = LexicalConfig(dataset=dataset, task=task, graph_cache_sha256=meta["sha256"])

    nn_ok = lex_ok = n = 0
    for fold in folds.test_folds:
        view = folds.view(base, fold)
        X = build_features(cfg, texts, bags, view.train_indices)
        preds = nearest_neighbour(X, view.train_indices, view.test_indices, base.labels)
        nn_ok += sum(int(p == y) for p, y in zip(preds, view.test_labels))
        source = f"{split} fold {fold}" if split == "random" else folds.split_source(fold)
        res = run_lexical(cfg, ckpt_root / split / f"{dataset}_lexical" / f"fold{fold}", df=df, view=view,
                          texts=texts, bags=bags, split_source=source)
        lex_ok += res["test_full"]["correct"] if "correct" in res["test_full"] else \
            round(res["test_full"]["accuracy"] * res["test_full"]["n"])
        n += len(view.test_indices)
    labels_test = [base.labels[i] for f in folds.test_folds for i in folds.rows(f) if i in base.labels]
    majority = max(labels_test.count(c) for c in set(labels_test))
    return {"nearest_neighbour": score(nn_ok, n), "lexical": score(lex_ok, n), "majority": score(majority, n)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["twitter16", "twitter15", "pheme"])
    p.add_argument("--ckpt-root", default=str(ROOT / "checkpoints" / "story_matching"))
    p.add_argument("--out", default=str(ROOT / "results" / "story_matching"))
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    print(f"{'dataset':<10} {'split':<8} {'nearest nb.':>12} {'lexical':>9} {'majority':>9}")
    for ds in args.datasets:
        for split in SPLITS:
            if split == "event" and ds not in EVENT_DATASETS:
                continue
            r = summary.setdefault(ds, {})[split] = run(ds, split, Path(args.ckpt_root))
            print(f"{ds:<10} {split:<8} {100 * r['nearest_neighbour']['accuracy']:12.1f} "
                  f"{100 * r['lexical']['accuracy']:9.1f} {100 * r['majority']['accuracy']:9.1f}", flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWritten: {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
