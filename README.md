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
* **Event-separated splits** of Wu and Hooi (ECML-PKDD 2022):
  `notebooks/colab_llm_zeroshot.ipynb` downloads them and scores Qwen2.5
  models zero-shot; outputs are in `psaresults/`.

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

Add `--split story` before the command name for the story-held-out folds.
Datasets: `twitter16`, `twitter15`, `pheme`. Runs resume from their last
completed epoch.

The notebooks in `notebooks/` run the same commands on Colab:
`colab_full_pipeline.ipynb` trains all three branches and the combination,
`colab_story.ipynb` the story-held-out folds, `colab_stage3.ipynb` the GWO
search.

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
