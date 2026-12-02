import importlib.util
from pathlib import Path

import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("story_matching", ROOT / "scripts" / "story_matching.py")
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)


def test_nearest_neighbour_copies_closest_training_label():
    X = sp.csr_matrix([[1, 0], [0, 1], [0.9, 0.1], [0.2, 3.0]])
    labels = {0: 2, 1: 3, 2: 0, 3: 1}
    # rows 2 and 3 are test; row 2 points along row 0, row 3 along row 1
    assert sm.nearest_neighbour(X, [0, 1], [2, 3], labels) == [2, 3]


def test_random_folds_are_ungrouped_and_cover_every_row():
    labels = [0, 1, 2, 3] * 10
    folds = sm.random_folds("twitter16", labels)
    assert sorted(set(folds.fold_of_row)) == [0, 1, 2, 3, 4]
    assert folds.group_of_row == list(range(40))
    assert all(folds.fold_of_row.count(k) == 8 for k in range(5))
