"""Isotonic-regression calibration and calibration metrics (ECE, Brier score, AUROC)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score


class IsotonicCalibrator:
    """Monotone map from raw self-consistency score to P(answer is correct), fit on held-out errands."""

    def __init__(self):
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
        self.fitted = False
        self.n_train = 0

    def fit(self, scores: Sequence[float], correct: Sequence[bool]) -> "IsotonicCalibrator":
        x, y = np.asarray(scores, float), np.asarray(correct, float)
        if len(x) < 2 or len(set(y)) < 2:
            raise ValueError("Need at least two held-out errands with both correct and incorrect answers.")
        self.model.fit(x, y)
        self.fitted, self.n_train = True, len(x)
        return self

    def predict(self, scores) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Calibrator is not fitted; run `uh-robot fit-calibrator` first.")
        return self.model.predict(np.atleast_1d(np.asarray(scores, float)))

    def __call__(self, score: float) -> float:
        return float(self.predict([score])[0])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "n_train": self.n_train}, path)

    @classmethod
    def load(cls, path: str | Path) -> "IsotonicCalibrator":
        d = joblib.load(path)
        c = cls()
        c.model, c.n_train, c.fitted = d["model"], d["n_train"], True
        return c


def expected_calibration_error(probs, correct, n_bins: int = 10) -> float:
    p, y = np.asarray(probs, float), np.asarray(correct, float)
    if len(p) == 0:
        return float("nan")
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def brier_score(probs, correct) -> float:
    p, y = np.asarray(probs, float), np.asarray(correct, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def auroc(probs, correct) -> float:
    y = np.asarray(correct, int)
    return float(roc_auc_score(y, np.asarray(probs, float))) if len(set(y)) == 2 else float("nan")


def reliability_table(probs, correct, n_bins: int = 10) -> list[dict]:
    p, y = np.asarray(probs, float), np.asarray(correct, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": int(m.sum()),
                         "mean_confidence": round(float(p[m].mean()), 3), "accuracy": round(float(y[m].mean()), 3)})
    return rows


def calibration_report(probs, correct) -> dict:
    return {"n": len(probs), "accuracy": float(np.mean(correct)) if len(correct) else float("nan"),
            "ece": expected_calibration_error(probs, correct), "brier": brier_score(probs, correct),
            "auroc": auroc(probs, correct), "reliability": reliability_table(probs, correct)}
