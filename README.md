# Leakage-controlled rumor detection

Rumor detection on Twitter15, Twitter16 (4-way veracity) and PHEME (rumour vs
non-rumour), evaluated on splits that keep near-duplicate posts, whole stories
or whole events out of the training data.

The detector has three branches trained on the same folds:

| Branch | Model | Code |
|---|---|---|
| Lexical | TF-IDF (source words and characters, thread bag of words) + logistic regression | `src/lexical.py` |
| Text | RoBERTa-base fine-tuned on the source post | `src/finetune.py`, `src/encoder_model.py` |
| Propagation | BiGCN over the reply tree | `src/propagation.py`, `src/propagation_model.py`, `src/train_propagation.py` |

Their class probabilities are averaged with weights chosen on a validation fold
that is never trained on (`src/stack.py`). A nested Grey Wolf Optimizer search
over BiGCN hyperparameters is in `src/gwo.py` / `src/run_tune.py`.

## Evaluation protocols

* **Grouped 5-fold CV** (`--split grouped`, default): near-duplicate source
  posts (character 3–5-gram TF-IDF, cosine ≥ 0.9) stay in one fold
  (`src/dedup.py`, `src/cv.py`). Fold k + 1 is the validation fold for test
  fold k, so each fold is 60 / 20 / 20.
* **Story-held-out 5-fold CV** (`--split story`): PHEME is grouped by event;
  Twitter15/16 by word TF-IDF clusters (cosine ≥ 0.3).
  `scripts/story_threshold_sensitivity.py` varies the threshold.
* **Event-separated split** of Wu and Hooi (ECML-PKDD 2022), Twitter15/16
  (`--split event`): their test events are fold 0 (the only test fold), their
  development events fold 1, their training events folds 2–4.
  `notebooks/colab_llm_zeroshot.ipynb` scores Qwen2.5 models zero-shot on the
  same split; outputs are in `psaresults/`.

Accuracy and macro-F1 are computed on pooled test predictions, with Wilson
intervals and exact McNemar tests between configurations on the same threads
(`src/evaluate.py`).

## Running

Python 3.12. Install a CUDA build of PyTorch first, then:

```
pip install -r requirements.txt
```

`scripts/setup_windows.ps1` does both on Windows.

```
python -m src.run_cv train   --dataset twitter16 --arm lexical   --ckpt-root <dir>   # CPU
python -m src.run_cv train   --dataset twitter16 --arm text_long --light --ckpt-root <dir>
python -m src.run_cv train   --dataset twitter16 --arm graph     --ckpt-root <dir>
python -m src.run_cv stack   --dataset twitter16 --members lexical text_long graph --tag full --ckpt-root <dir>
python -m src.run_cv compare --dataset twitter16 --ckpt-root <dir>
```

Add `--split story` or `--split event` before the command name for the
other protocols.
Datasets: `twitter16`, `twitter15`, `pheme`. Runs resume from their last
completed epoch.

The notebooks in `notebooks/` run the same commands on Colab:
`colab_full_pipeline.ipynb` trains all three branches and the combination,
`colab_story.ipynb` the story-held-out folds, `colab_stage3.ipynb` the GWO
search.

## Unseen events and stories in one run

On a Windows machine with an NVIDIA GPU:

```
git clone https://github.com/Miyonk/leakage_controlled_rumor_detection.git
cd leakage_controlled_rumor_detection
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
.venv\Scripts\python scripts/run_unseen_experiments.py
```

It trains all three branches and both stacks on the event-separated split
(Twitter16, Twitter15) and then on the story-held-out folds (Twitter16,
Twitter15, PHEME), resuming where it stopped if run again, and copies the
comparisons to `unseen_results/`.

To repeat the event split with five seeds (a few minutes per seed):

```
.venv\Scripts\python scripts/run_unseen_experiments.py --only event --seeds 42 43 44 45 46 --out seeds_results
```

Each seed has its own checkpoints; `seeds_results/summary.txt` gives the mean
and standard deviation of every configuration and paired difference.

## Story-matching baseline

```
python scripts/story_matching.py
```

Scores a nearest-neighbour baseline (the label of the most similar training
thread) and the lexical branch on random, grouped, story-held-out and
event-separated splits; CPU only, a few minutes. Output:
`results/story_matching/summary.json`.

## Data

`data/raw` and `data/processed` hold the three datasets as CSV,
`data/graphs` the reply trees with bag-of-words node features, and
`data/splits` the fold files. Twitter15/16 reply text is not public, so
thread content comes from the bag-of-words release of Ma et al. (2018).

## Tests

```
pip install pytest
python -m pytest tests
```
