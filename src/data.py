"""Data utilities: simulate and preprocess transactions."""
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.utils import resample


def simulate_transactions(n_samples: int = 1000, fraud_ratio: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """
    Simulate a simple transactions dataset.

    Columns:
        - TransactionAmount
        - TransactionTime (hour 0-23)
        - IsForeign (0/1)
        - IsHighRiskCountry (0/1)
        - Fraud (0/1)
    """
    rng = np.random.RandomState(seed)
    data = {
        "TransactionAmount": rng.exponential(scale=100, size=n_samples),
        "TransactionTime": rng.randint(0, 24, size=n_samples),
        "IsForeign": rng.randint(0, 2, size=n_samples),
        "IsHighRiskCountry": rng.randint(0, 2, size=n_samples),
        "Fraud": np.zeros(n_samples, dtype=int),
    }

    fraud_indices = rng.choice(n_samples, int(fraud_ratio * n_samples), replace=False)
    data["Fraud"][fraud_indices] = 1

    return pd.DataFrame(data)


def balance_via_upsample(df: pd.DataFrame, target_col: str = "Fraud", seed: int = 42) -> pd.DataFrame:
    """
    Balance the dataset by upsampling the minority class to match the majority count.
    """
    majority = df[df[target_col] == 0]
    minority = df[df[target_col] == 1]

    if len(minority) == 0:
        return df.copy()

    minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=seed)
    balanced = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return balanced
