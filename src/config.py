"""
Paths, dataset names and task views shared by the pipeline.

Task views: ``arm_a`` is the 4-way veracity task, ``arm_b`` rumour vs
non-rumour, ``arm_d`` false vs true.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

ARMS = ("arm_b", "arm_a", "arm_d")
DATASETS = ("twitter16", "twitter15", "pheme")
DOUT_BY_ARM = {"arm_b": 2, "arm_a": 4, "arm_d": 2}


def replace_file(src: os.PathLike | str, dst: os.PathLike | str) -> None:
    """``os.replace`` with retries for Windows file-lock races.

    Antivirus/indexer handles can briefly hold a freshly written temp file,
    which surfaces as ``PermissionError: [WinError 5]`` on overwrite.  Retrying
    keeps the write atomic without weakening the crash-safety guarantee.
    """
    import time

    src, dst = Path(src), Path(dst)
    last_error: Exception | None = None
    for attempt in range(30):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:  # pragma: no cover - Windows specific
            last_error = exc
            time.sleep(0.05 * (attempt + 1) / 5)
    raise last_error  # type: ignore[misc]


@dataclass
class Config:
    """Selects one task view of one dataset."""

    task_arm: str = "arm_b"
    dataset_name: str = "twitter16"

    def __post_init__(self) -> None:
        if self.task_arm not in ARMS:
            raise ValueError(f"task_arm must be one of {ARMS}, got {self.task_arm!r}")
        if self.dataset_name not in DATASETS:
            raise ValueError(f"dataset_name must be one of {DATASETS}, got {self.dataset_name!r}")
