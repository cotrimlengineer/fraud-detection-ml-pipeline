"""Model wrapper: build, train, save and load the pipeline."""
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class FraudModel:
    def __init__(self, pipeline: Pipeline | None = None):
        if pipeline is None:
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000)),
                ]
            )
        self.pipeline = pipeline

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.pipeline.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # returns score for positive class
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "FraudModel":
        pipeline = joblib.load(str(path))
        return cls(pipeline)
