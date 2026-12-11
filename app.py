import json
import math
from pathlib import Path

import streamlit as st


@st.cache_data
def load_model():
    return json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1 + exponent)


def predict(model, inputs):
    features = [
        math.log1p(inputs[field]) if field in model["log1p_fields"] else inputs[field]
        for field in model["fields"]
    ]
    probabilities = []
    for member in model["members"]:
        score = member["intercept"] + sum(
            (value - mean) / scale * weight
            for value, mean, scale, weight in zip(
                features, member["mean"], member["scale"], member["coefficients"], strict=True
            )
        )
        probabilities.append(sigmoid(score))
    lower, upper = model["mean_probability_clip"]
    pooled = min(upper, max(lower, sum(probabilities) / len(probabilities)))
    calibration = model["calibration"]
    return sigmoid(calibration["intercept"] + calibration["slope"] * math.log(pooled / (1 - pooled)))


THRESHOLD = 0.11222002952034


def risk_category(probability):
    if probability >= THRESHOLD:
        return "elevated", "Elevated risk"
    return "lower", "Lower risk"


st.set_page_config(page_title="Significant hepatic steatosis risk calculator", layout="wide")
st.markdown("""
<style>
.stApp {background:#eaf0f3;color:#142b39}
.block-container {max-width:1120px;padding-top:3rem}
div[data-testid="stForm"] {background:#f7fafb;border-radius:14px}
div[data-testid="stFormSubmitButton"] button {background:#126764;border-color:#126764;color:white}
.result {display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:1rem;
  min-height:100px;padding:1rem 1.2rem;border-radius:12px;color:#142b39;border:1px solid #dce7ea}
.result strong {font-size:clamp(2.5rem,5vw,3.7rem);line-height:1;font-variant-numeric:tabular-nums}
.result.lower {background:#edf8f2;border-color:#a4d5be}
.result.elevated {background:#fff5e7;border-color:#edc393}
.risk-label {border-radius:10px;color:white;font-size:1.15rem;font-weight:700;padding:.7rem 1.1rem}
.lower .risk-label {background:#14624b}
.elevated .risk-label {background:#8c430b}
</style>
""", unsafe_allow_html=True)
st.title("Significant hepatic steatosis risk calculator")

form_column, result_column = st.columns([1, 1.25], gap="medium")
with form_column, st.form("prediction"):
    left, right = st.columns(2)
    with left:
        whtr = st.number_input("Waist-to-height ratio", min_value=0.0, value=None, format="%.4f")
        tg = st.number_input("Triglycerides (mmol/L)", min_value=0.0, value=None)
        insulin = st.number_input("Fasting insulin (μIU/mL)", min_value=0.0, value=None)
    with right:
        alt = st.number_input("ALT (U/L)", min_value=0.0, value=None)
        ldl = st.number_input("LDL-C (mmol/L)", min_value=0.0, value=None)
        submitted = st.form_submit_button("Calculate risk", type="primary", width="stretch")
    if submitted:
        st.session_state.pop("probability", None)
        inputs = dict(whtr=whtr, alt=alt, tg=tg, ldl=ldl, fasting_insulin=insulin)
        if any(value is None or not math.isfinite(value) or value <= 0 for value in inputs.values()):
            st.error("Enter a positive number for each measurement.")
        else:
            st.session_state.probability = predict(load_model(), inputs)

with result_column, st.container(border=True):
    st.subheader("Predicted probability and risk category")
    probability = st.session_state.get("probability")
    if probability is None:
        st.markdown('<div class="result">Enter the five measurements and select Calculate risk.</div>',
                    unsafe_allow_html=True)
    else:
        category, label = risk_category(probability)
        st.markdown(
            f'<div class="result {category}" role="status"><strong>{probability:.1%}</strong>'
            f'<span class="risk-label">{label}</span></div>',
            unsafe_allow_html=True,
        )
