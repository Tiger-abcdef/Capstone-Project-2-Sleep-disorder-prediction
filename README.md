# Sleep Disorder Risk Check

A Streamlit app that estimates the chance an adult has a **doctor-diagnosed sleep disorder**
from basic sleep, body, health-history and mood answers.

The model is a logistic regression trained on **NHANES 2005–2014** (28,415 US adults aged 20+).

| Metric (unseen NHANES adults) | Value |
|---|---|
| AUC | 0.749 |
| Diagnosed cases found (recall) | 64% |
| Predicted label | 1 = sleep disorder when estimated chance ≥ 8.1% (the survey average), else 0 |

> This is a screening estimate for learning purposes, **not a medical diagnosis**.

## How it works
- `sleep_disorder_model.joblib` holds the trained pipeline (median fill → scaling → logistic regression),
  the 17 feature names in order, the 8.1% cutoff and the scikit-learn version (1.6.1).
- `predict.py` turns answers into those 17 features with the same rules as the training notebook:
  - `short_sleep` = under 7 hours, `long_sleep` = over 9 hours
  - `bmi_level` from height and weight: 0 under 18.5, 1 under 25, 2 under 30, 3 for 30+
  - `age_x_bmi` = age × BMI level, with age capped at 80
  - `mood_score` = average of six past-2-week mood questions (0–3), needs at least 4 answers
  - `exam_missing` = 1 when both BMI and blood pressure are unknown
- The **"What moved your estimate"** chart shows each factor's effect compared with an average survey adult.

## Run locally
```bash
python -m venv .venv
.venv/Scripts/activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
streamlit run app.py
```

## Tests
```bash
pytest
```
The tests check the feature rules against the notebook, the probability against the logistic formula,
and the app itself using Streamlit's `AppTest`.

## Deploy on Streamlit Community Cloud
Choose this repo, branch `main`, main file `app.py`, and **Python 3.12** under Advanced settings.
(Python 3.14 has no ready-made scikit-learn 1.6.1 package, which the saved model needs.)

## Data
[NHANES](https://wwwn.cdc.gov/nchs/nhanes/) and the
[Kaggle Sleep Disorder Prediction Challenge](https://www.kaggle.com/competitions/sleep-disorder-prediction-challenge) (outside test only).
