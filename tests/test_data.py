from src.config import Config
from src.data import build_arm_view


def test_twitter16_arm_counts():
    expected = {
        "arm_b": (572, 82, 164),
        "arm_a": (572, 82, 164),
        "arm_d": (288, 41, 83),
    }
    for arm, counts in expected.items():
        view = build_arm_view(Config(task_arm=arm, dataset_name="twitter16"))
        actual = (len(view.train_indices), len(view.val_indices), len(view.test_indices))
        assert actual == counts


def test_arm_d_excludes_non_rumour_and_unverified():
    view = build_arm_view(Config(task_arm="arm_d", dataset_name="twitter16"))
    assert set(view.labels.values()) == {0, 1}
    assert len(view.labels) == 205 + 207


def test_arm_b_label_mapping():
    view = build_arm_view(Config(task_arm="arm_b", dataset_name="twitter16"))
    assert set(view.labels.values()) == {0, 1}
    assert len(view.labels) == 818


def test_splits_disjoint():
    view = build_arm_view(Config(task_arm="arm_a", dataset_name="twitter15"))
    train, val, test = set(view.train_indices), set(view.val_indices), set(view.test_indices)
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train) + len(val) + len(test) == 1490
