import math

import numpy as np
import pytest

from predict import (
    LABELS, Answers, bmi_level, build_features, explain, load_bundle, predict_label, predict_probability,
)


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def person(**changes):
    base = dict(
        age=45, male=False, sleep_hours=7, high_bp=False, diabetes=False, smoked=False,
        general_health=3, mood=[0] * 6, height_cm=170, weight_kg=75, waist_cm=95,
        systolic=120, diastolic=75, heart_rate=72,
    )
    base.update(changes)
    return Answers(**base)


def row(bundle, **changes):
    return build_features(person(**changes), bundle["features"]).iloc[0]


def test_bundle_contents(bundle):
    assert len(bundle["features"]) == 17
    assert 0 < bundle["cutoff"] < 1
    assert list(bundle["model"].feature_names_in_) == bundle["features"]


def test_columns_follow_model_order(bundle):
    X = build_features(person(), bundle["features"])
    assert list(X.columns) == bundle["features"]
    assert X.shape == (1, 17)


@pytest.mark.parametrize("value, level", [(18.4, 0), (18.5, 1), (24.9, 1), (25, 2), (29.9, 2), (30, 3), (45, 3)])
def test_bmi_levels_match_notebook(value, level):
    # Notebook: pd.cut(BMI, [0, 18.5, 25, 30, inf], right=False)
    assert bmi_level(value) == level


def test_bmi_level_missing():
    assert math.isnan(bmi_level(None))


@pytest.mark.parametrize("hours, short, long", [(6.5, 1, 0), (7, 0, 0), (9, 0, 0), (9.5, 0, 1)])
def test_sleep_flags(bundle, hours, short, long):
    r = row(bundle, sleep_hours=hours)
    assert (r.short_sleep, r.long_sleep) == (short, long)


def test_age_capped_at_80_and_interaction(bundle):
    r = row(bundle, age=92, height_cm=170, weight_kg=95)  # BMI 32.9 -> level 3
    assert r.age == 80
    assert r.bmi_level == 3
    assert r.age_x_bmi == 240


def test_mood_score_is_mean_and_needs_four_answers(bundle):
    assert row(bundle, mood=[3, 3, 0, 0, 0, 0]).mood_score == 1.0
    assert math.isnan(row(bundle, mood=[3, 3, 3, None, None, None]).mood_score)


def test_unknown_measurements_mark_exam_missing(bundle):
    r = row(bundle, height_cm=None, weight_kg=None, waist_cm=None, systolic=None, diastolic=None, heart_rate=None)
    assert r.exam_missing == 1
    assert np.isnan([r.bmi_level, r.age_x_bmi, r.systolic, r.waist]).all()
    assert row(bundle).exam_missing == 0


def test_probability_matches_manual_logistic_formula(bundle):
    X = build_features(person(), bundle["features"])
    imp, scale, clf = bundle["model"].named_steps.values()
    z = scale.transform(imp.transform(X))
    expected = 1 / (1 + np.exp(-(clf.intercept_[0] + z @ clf.coef_[0])))
    assert predict_probability(bundle, X) == pytest.approx(expected[0])


def test_missing_measurements_still_predict(bundle):
    X = build_features(person(height_cm=None, weight_kg=None, waist_cm=None, systolic=None, diastolic=None,
                              heart_rate=None), bundle["features"])
    assert 0 < predict_probability(bundle, X) < 1


def test_risk_moves_in_expected_direction(bundle):
    low = person(age=30, sleep_hours=8, general_health=1, waist_cm=80, weight_kg=62)
    high = person(age=60, sleep_hours=5, high_bp=True, diabetes=True, smoked=True, general_health=5,
                  mood=[3] * 6, waist_cm=125, weight_kg=120)
    p_low, p_high = (predict_probability(bundle, build_features(a, bundle["features"])) for a in (low, high))
    assert p_low < bundle["cutoff"] < p_high
    assert predict_label(p_low, bundle["cutoff"]) == 0
    assert predict_label(p_high, bundle["cutoff"]) == 1


def test_label_uses_cutoff_inclusively(bundle):
    c = bundle["cutoff"]
    assert predict_label(c, c) == 1
    assert predict_label(c - 1e-9, c) == 0
    assert LABELS == {0: "No sleep disorder", 1: "Sleep disorder"}


def test_explanation_adds_up_to_prediction(bundle):
    X = build_features(person(sleep_hours=5, mood=[2] * 6), bundle["features"])
    effects = explain(bundle, X)
    logit = bundle["model"].named_steps["logisticregression"].intercept_[0] + effects.effect.sum()
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(predict_probability(bundle, X))
    assert effects.effect.abs().is_monotonic_decreasing
    top = effects.iloc[0]
    assert top.factor == "Mood" and top.effect > 0
