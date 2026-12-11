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
.block-container {max-width:1240px;padding:3rem clamp(1rem,3vw,3rem) 2.5rem}
.page-title {background:#1e3458;border-radius:22px;padding:clamp(1.4rem,4vw,3.4rem);margin-bottom:.6rem}
.page-title h1 {color:white;font-size:clamp(1.7rem,3.2vw,2.6rem);line-height:1.18;margin:0;padding:0}
[data-testid="stForm"],.st-key-probability_card,.st-key-risk_card {background:white;border:1px solid #d2dbe6;
  border-radius:18px;padding:clamp(1rem,2.3vw,1.7rem)}
[data-testid="stNumberInput"] label p {font-size:1rem;font-weight:600}
[data-testid="stNumberInput"] input {min-height:2.75rem;font-size:1.06rem}
div[data-testid="stFormSubmitButton"] button {min-height:3rem;background:#28579c;border-color:#28579c;color:white}
.probability,.risk {display:flex;align-items:center;border-radius:13px;padding:clamp(1rem,2.6vw,1.8rem);
  border:1px solid #d2dfe9;background:#edf3fb;color:#182e49}
.probability {min-height:135px}
.probability strong {font-size:clamp(3rem,6vw,5rem);line-height:1;font-variant-numeric:tabular-nums}
.risk.lower {background:#eef5ff;border-color:#bfd3ee}
.risk.elevated {background:#fdf0f1;border-color:#efc2c8}
.risk-label {border-radius:9px;color:white;font-size:1.2rem;font-weight:700;padding:.75rem 1.2rem}
.lower .risk-label {background:#28579c}
.elevated .risk-label {background:#a12840}
</style>
""", unsafe_allow_html=True)
st.markdown(
    '<header class="page-title"><h1>Significant hepatic steatosis risk calculator</h1></header>',
    unsafe_allow_html=True,
)

form_column, result_column = st.columns([44, 56], gap="medium")
with form_column, st.form("prediction"):
    st.subheader("Predictor inputs")
    fields = [
        ("whtr", "Waist-to-height ratio", "%.4f"),
        ("alt", "ALT (U/L)", "%.2f"),
        ("tg", "Triglycerides (mmol/L)", "%.2f"),
        ("ldl", "LDL-C (mmol/L)", "%.2f"),
        ("fasting_insulin", "Fasting insulin (μIU/mL)", "%.2f"),
    ]
    inputs = {
        key: st.number_input(label, min_value=0.0, value=None, format=number_format)
        for key, label, number_format in fields
    }
    if st.form_submit_button("Calculate risk", type="primary", width="stretch"):
        st.session_state.pop("probability", None)
        if any(value is None or not math.isfinite(value) or value <= 0 for value in inputs.values()):
            st.error("Enter a positive number for each measurement.")
        else:
            st.session_state.probability = predict(load_model(), inputs)

with result_column:
    probability = st.session_state.get("probability")
    with st.container(border=True, key="probability_card"):
        st.subheader("Predicted probability")
        if probability is None:
            st.markdown('<div class="probability">Enter the five measurements and select Calculate risk.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="probability" role="status"><strong>{probability:.1%}</strong></div>',
                        unsafe_allow_html=True)
    with st.container(border=True, key="risk_card"):
        st.subheader("Risk category")
        if probability is None:
            st.markdown('<div class="risk">Awaiting calculation</div>', unsafe_allow_html=True)
        else:
            category, label = risk_category(probability)
            st.markdown(f'<div class="risk {category}" role="status"><span class="risk-label">{label}</span></div>',
                        unsafe_allow_html=True)
