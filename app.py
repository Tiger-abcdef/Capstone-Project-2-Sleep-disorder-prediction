"""Streamlit app: estimate the chance of a diagnosed sleep disorder."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predict import (
    GENERAL_HEALTH,
    MOOD_QUESTIONS,
    MOOD_SCALE,
    Answers,
    bmi,
    build_features,
    explain,
    load_bundle,
    LABELS,
    predict_label,
    predict_probability,
)

st.set_page_config(page_title="Sleep Disorder Risk", page_icon="🌙", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


bundle = get_bundle()
cutoff = bundle["cutoff"]
YES_NO = ["No", "Yes"]

st.title("🌙 Sleep Disorder Risk Check")
st.write(
    "Answer a few questions about your sleep, body and health. A model trained on "
    "28,415 US adults (NHANES 2005–2014) estimates the chance that a doctor has "
    "diagnosed you with a sleep disorder."
)

left, right = st.columns([1.4, 1], gap="large")

with left:
    with st.container(border=True):
        st.subheader("About you")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 20, 100, 45, help="Ages over 80 are treated as 80, as in training.")
        sex = c2.radio("Sex", ["Female", "Male"], horizontal=True)
        sleep_hours = c3.number_input(
            "Sleep per night (hours)", 0.0, 24.0, 7.0, step=0.5, help="Usual hours on weekdays or workdays."
        )

    with st.container(border=True):
        st.subheader("Body and heart")
        no_measures = st.checkbox("I don't know my measurements", help="The model fills in typical values instead.")
        c1, c2, c3 = st.columns(3)
        height = c1.number_input("Height (cm)", 120, 220, 170, disabled=no_measures)
        weight = c2.number_input("Weight (kg)", 30, 250, 75, disabled=no_measures)
        waist = c3.number_input("Waist (cm)", 50, 200, 95, disabled=no_measures)
        c1, c2, c3 = st.columns(3)
        systolic = c1.number_input("Blood pressure, top (systolic)", 70, 250, 120, disabled=no_measures)
        diastolic = c2.number_input("Blood pressure, bottom (diastolic)", 30, 150, 75, disabled=no_measures)
        heart_rate = c3.number_input("Resting heart rate (bpm)", 30, 200, 72, disabled=no_measures)
        if not no_measures:
            body_mass = bmi(height, weight)
            st.caption(f"Your BMI: **{body_mass:.1f}**")
            if diastolic >= systolic:
                st.warning("The bottom blood pressure number is usually lower than the top one.")

    with st.container(border=True):
        st.subheader("Health history")
        c1, c2 = st.columns(2)
        high_bp = c1.radio("Has a doctor ever said you have high blood pressure?", YES_NO, horizontal=True)
        diabetes = c2.radio(
            "Has a doctor ever said you have diabetes?", YES_NO, horizontal=True, help="Borderline diabetes counts as No."
        )
        c1, c2 = st.columns(2)
        smoked = c1.radio("Have you smoked at least 100 cigarettes in your life?", YES_NO, horizontal=True)
        health = c2.select_slider("How is your health in general?", list(GENERAL_HEALTH), value="Good")

    with st.container(border=True):
        st.subheader("Mood in the past 2 weeks")
        st.caption("How often have you been bothered by the following?")
        mood = [
            MOOD_SCALE[st.select_slider(q, list(MOOD_SCALE), value="Not at all", key=f"mood_{i}")]
            for i, q in enumerate(MOOD_QUESTIONS)
        ]

measured = not no_measures
answers = Answers(
    age=age,
    male=sex == "Male",
    sleep_hours=sleep_hours,
    high_bp=high_bp == "Yes",
    diabetes=diabetes == "Yes",
    smoked=smoked == "Yes",
    general_health=GENERAL_HEALTH[health],
    mood=mood,
    height_cm=height if measured else None,
    weight_kg=weight if measured else None,
    waist_cm=waist if measured else None,
    systolic=systolic if measured else None,
    diastolic=diastolic if measured else None,
    heart_rate=heart_rate if measured else None,
)
X = build_features(answers, bundle["features"])
prob = predict_probability(bundle, X)
label = predict_label(prob, cutoff)

with right:
    with st.container(border=True):
        st.subheader("Model prediction")
        message = f"#### {LABELS[label]}\nPredicted class: **{label}** ({'yes' if label else 'no'})"
        if label:
            st.error(message, icon="⚠️")
        else:
            st.success(message, icon="✅")
        st.metric(
            "Estimated chance of a diagnosed sleep disorder",
            f"{prob:.1%}",
            delta=f"{(prob - cutoff) * 100:+.1f} points vs cutoff ({cutoff:.1%})",
            delta_color="inverse",
        )
        st.progress(min(prob, 1.0))
        st.caption(
            f"The model predicts **Sleep disorder** when the chance is **{cutoff:.1%} or higher**. "
            "That cutoff is the share of surveyed adults with a diagnosis, chosen in training "
            "because diagnoses are rare. Updates as you change your answers."
        )

    with st.container(border=True):
        st.subheader("What moved your estimate")
        st.caption(
            "Compared with an average adult in the survey. "
            ":red[Red bars raise] your estimate, :blue[blue bars lower] it."
        )
        effects = explain(bundle, X)
        shown = effects[effects.effect.abs() >= 0.02].head(8)
        if shown.empty:
            st.write("Your answers are close to the average adult's.")
        else:
            shown = shown.assign(direction=np.where(shown.effect > 0, "Raises", "Lowers"))
            chart = (
                alt.Chart(shown)
                .mark_bar(cornerRadius=3)
                .encode(
                    x=alt.X("effect:Q", title="Effect on risk (log-odds)"),
                    y=alt.Y("factor:N", sort=list(shown.factor), title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(domain=["Raises", "Lowers"], range=["#d94a57", "#3b82c4"]),
                        legend=None,
                    ),
                    tooltip=["factor", "direction", alt.Tooltip("effect:Q", format="+.2f")],
                )
                .properties(height=30 * len(shown) + 20)
            )
            st.altair_chart(chart, width="stretch")

    st.info(
        "**This is a screening estimate, not a diagnosis.** If you snore loudly, stop breathing "
        "in your sleep, or feel very sleepy in the day, talk to a doctor.",
        icon="🩺",
    )

    with st.expander("About the model"):
        st.markdown(
            f"""
- **Model:** logistic regression on 17 features (sleep, body, blood pressure, health history, mood).
- **Data:** NHANES 2005–2014, 28,415 US adults aged 20+. About **{cutoff:.1%}** had a diagnosed sleep disorder.
- **Accuracy on unseen adults:** AUC **0.749** (0.5 is guessing, 1.0 is perfect).
- **Label:** trained to predict 1 = sleep disorder (a doctor told them) or 0 = none.
- **Cutoff:** a chance of {cutoff:.1%} or higher is labelled 1. This finds 64% of diagnosed cases,
  but 83% of people labelled 1 have no diagnosis.
- **Limits:** undiagnosed people count as "no disorder", and the model may not work outside the US.
"""
        )
