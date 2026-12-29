"""Prediction logic for the sleep disorder app.

Turns a person's answers into the 17 features the saved model expects,
using the same rules as the training notebook, then scores and explains them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "sleep_disorder_model.joblib"

# Answer scales, matching the NHANES questions used in training.
GENERAL_HEALTH = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}
MOOD_SCALE = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
MOOD_QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed or hopeless",
    "Poor appetite or overeating",
    "Feeling bad about yourself",
    "Trouble concentrating",
    "Moving or speaking slowly, or being restless",
]

# Which model features belong to which plain-language factor.
FACTOR_GROUPS = {
    "Age": ["age"],
    "Sex": ["male"],
    "Sleep hours": ["sleep_hours", "short_sleep", "long_sleep"],
    "Body size": ["bmi_level", "age_x_bmi", "waist"],
    "Blood pressure reading": ["systolic", "diastolic"],
    "Heart rate": ["heart_rate"],
    "High BP diagnosis": ["high_bp"],
    "Diabetes": ["diabetes"],
    "Smoking": ["smoked"],
    "General health": ["general_health"],
    "Mood": ["mood_score"],
    "No measurements": ["exam_missing"],
}

AVERAGE_RISK_LABEL = "average adult in the survey"


@dataclass
class Answers:
    """One person's answers. Measurements may be None when unknown."""

    age: float
    male: bool
    sleep_hours: float
    high_bp: bool
    diabetes: bool
    smoked: bool
    general_health: int  # 1 excellent .. 5 poor
    mood: list = field(default_factory=lambda: [0] * 6)  # each 0..3 or None
    height_cm: float | None = None
    weight_kg: float | None = None
    waist_cm: float | None = None
    systolic: float | None = None
    diastolic: float | None = None
    heart_rate: float | None = None


def load_bundle(path: Path = MODEL_PATH) -> dict:
    bundle = joblib.load(path)
    missing = {"model", "features", "cutoff"} - set(bundle)
    if missing:
        raise ValueError(f"Model file is missing: {sorted(missing)}")
    return bundle


def bmi(height_cm: float | None, weight_kg: float | None) -> float | None:
    if not height_cm or not weight_kg:
        return None
    return weight_kg / (height_cm / 100) ** 2


def bmi_level(value: float | None) -> float:
    """0 underweight (<18.5), 1 normal (<25), 2 overweight (<30), 3 obese."""
    if value is None:
        return np.nan
    return float(np.searchsorted([18.5, 25, 30], value, side="right"))


def _num(x) -> float:
    return np.nan if x is None else float(x)


def build_features(a: Answers, feature_order: list[str]) -> pd.DataFrame:
    """One-row table in the model's feature order, built as in the notebook."""
    age = min(float(a.age), 80.0)  # training data capped age at 80
    hours = _num(a.sleep_hours)
    level = bmi_level(bmi(a.height_cm, a.weight_kg))
    systolic = _num(a.systolic)

    mood = [m for m in a.mood if m is not None]
    mood_score = float(np.mean(mood)) if len(mood) >= 4 else np.nan

    row = {
        "age": age,
        "male": float(bool(a.male)),
        "sleep_hours": hours,
        "short_sleep": np.nan if np.isnan(hours) else float(hours < 7),
        "long_sleep": np.nan if np.isnan(hours) else float(hours > 9),
        "bmi_level": level,
        "age_x_bmi": age * level,
        "systolic": systolic,
        "diastolic": _num(a.diastolic),
        "heart_rate": _num(a.heart_rate),
        "high_bp": float(bool(a.high_bp)),
        "diabetes": float(bool(a.diabetes)),
        "smoked": float(bool(a.smoked)),
        "general_health": float(a.general_health),
        "mood_score": mood_score,
        "waist": _num(a.waist_cm),
        "exam_missing": float(np.isnan(level) and np.isnan(systolic)),
    }
    return pd.DataFrame([row])[list(feature_order)]


def predict_probability(bundle: dict, X: pd.DataFrame) -> float:
    return float(bundle["model"].predict_proba(X)[0, 1])


def explain(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """How much each factor moves this person's log-odds compared with an
    average survey adult (positive = raises the estimate)."""
    model = bundle["model"]
    z, clf = model[:-1].transform(X), model[-1]  # filled-in and scaled values
    per_feature = pd.Series(clf.coef_[0] * z[0], index=bundle["features"])
    rows = [
        {"factor": name, "effect": float(per_feature[cols].sum())}
        for name, cols in FACTOR_GROUPS.items()
    ]
    return pd.DataFrame(rows).sort_values("effect", key=abs, ascending=False, ignore_index=True)


LABELS = {0: "No sleep disorder", 1: "Sleep disorder"}


def predict_label(prob: float, cutoff: float) -> int:
    """The model's class (1 = sleep disorder), using the cutoff chosen in training."""
    return int(prob >= cutoff)
