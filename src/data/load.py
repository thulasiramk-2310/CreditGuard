"""Load raw Home Credit Default Risk CSVs into pandas DataFrames.

This module only reads from ``data/raw/``. It performs no cleaning or feature
engineering — that lives in ``src/features/pipeline.py`` so the exact same
transform is reused at inference time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import RAW_FILES


def _read_csv(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected raw file not found: {path}\n"
            "Have you pulled the dataset? See README 'Phase 0 — dataset pull'."
        )
    return pd.read_csv(path, nrows=nrows)


def load_application_train(nrows: Optional[int] = None) -> pd.DataFrame:
    """Main training table, including the ``TARGET`` column."""
    return _read_csv(RAW_FILES["application_train"], nrows=nrows)


def load_application_test(nrows: Optional[int] = None) -> pd.DataFrame:
    """Held-out application table with no ``TARGET`` (Kaggle scoring set)."""
    return _read_csv(RAW_FILES["application_test"], nrows=nrows)


def load_bureau(nrows: Optional[int] = None) -> pd.DataFrame:
    """Prior credits reported to the credit bureau (one-to-many per applicant)."""
    return _read_csv(RAW_FILES["bureau"], nrows=nrows)


def load_previous_application(nrows: Optional[int] = None) -> pd.DataFrame:
    """Applicant's previous Home Credit applications (one-to-many)."""
    return _read_csv(RAW_FILES["previous_application"], nrows=nrows)


def load_all(nrows: Optional[int] = None) -> dict[str, pd.DataFrame]:
    """Load every raw table keyed by name. Handy for EDA and validation."""
    return {
        "application_train": load_application_train(nrows),
        "application_test": load_application_test(nrows),
        "bureau": load_bureau(nrows),
        "previous_application": load_previous_application(nrows),
    }


if __name__ == "__main__":
    for name, df in load_all(nrows=1000).items():
        print(f"{name:24s} {df.shape}")
