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


st.set_page_config(page_title="Hepatic Steatosis Probability Calculator", layout="wide")
st.markdown("""
<style>
.stApp {background:#f3f6fb;color:#142541;}
.block-container {max-width:1120px;padding-top:3rem;padding-bottom:3rem;}
.hero {padding:1.55rem 1.8rem;border-radius:20px;background:#16365e;color:#fff;margin-bottom:1.3rem;}
.hero h1 {font-size:clamp(1.6rem,4vw,2.4rem);color:#fff;margin:0;}
.hero p {margin:.45rem 0 0;color:#dce9fc;}
div[data-testid="stForm"],div[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:16px;}
.result {padding:1.15rem 1.3rem;border-radius:14px;background:#eaf2fe;color:#173b67;}
.result strong {display:block;font-size:clamp(2rem,7vw,3.8rem);line-height:1.2;color:#1958ae;}
.result p {margin:.35rem 0 0;}
.result-ready {padding:0;overflow:hidden;text-align:center;background:#fff;border:1px solid #dce5f1;}
.result-title {background:#16365e;color:#fff;padding:.8rem;margin:0;font-size:1.2rem;}
.result-body {padding:1rem;}
.result-ready strong {color:#142541;}
.probability-band {display:inline-block;margin:.55rem 0;padding:.3rem .7rem;border-radius:99px;font-weight:650;}
.band-low {background:#dcecff;}
.band-intermediate {background:#ffe5a8;}
.band-high {background:#f8d7dc;}
.band-scale {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.25rem;margin-top:.85rem;}
.band-scale span {border:2px solid transparent;border-radius:7px;padding:.3rem .1rem;font-size:clamp(.65rem,2vw,.9rem);}
.band-scale [aria-current="true"] {border-color:#16365e;font-weight:700;}
.shap-row {display:grid;grid-template-columns: minmax(6.5rem,1fr) 2fr 3rem;gap:.55rem;align-items:center;margin:.55rem 0;font-size:.85rem;}
.shap-track {background:#e8eff8;border-radius:5px;height:.52rem;overflow:hidden;}
.shap-fill {display:block;background:#3478c8;height:100%;border-radius:5px;}
div[data-testid="stFormSubmitButton"] button {background:#1958ae;border-color:#1958ae;color:white;}
@media (max-width:600px) {
  .block-container {padding:2rem .85rem;}
  .hero {padding:1.1rem;}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 100%;min-width:0;}
  .shap-row {grid-template-columns:minmax(5.5rem,1fr) 1fr 2.8rem;}
}
</style>
<section class="hero">
  <h1>Hepatic Steatosis Probability Calculator</h1>
  <p>Estimate the probability of significant hepatic steatosis (MRI-PDFF ≥ 10%) using five predictors.</p>
</section>
""", unsafe_allow_html=True)

fields = [
    ("whtr", "Waist-to-height ratio (WHtR)", "Waist circumference divided by height, using the same units for both."),
    ("alt", "Alanine aminotransferase (ALT), U/L", None),
    ("tg", "Triglycerides (TG), mmol/L", None),
    ("ldl", "Low-density lipoprotein cholesterol (LDL-C), mmol/L", None),
    ("fasting_insulin", "Fasting insulin, μIU/mL", None),
]
importance = [
    ("Triglycerides", 7.7263),
    ("ALT", 7.3733),
    ("Fasting insulin", 6.5173),
    ("Waist-to-height ratio (WHtR)", 5.5945),
    ("LDL-C", 2.3647),
]
form_column, result_column = st.columns([1, 1.25], gap="medium")
with form_column, st.form("prediction"):
    st.subheader("Predictor inputs")
    inputs = {
        key: st.number_input(label, min_value=0.0, value=None, format="%.4f", help=help_text)
        for key, label, help_text in fields
    }
    submitted = st.form_submit_button("Calculate probability", type="primary", width="stretch")
    if submitted:
        st.session_state.pop("probability", None)
        if any(value is None or not math.isfinite(value) or value <= 0 for value in inputs.values()):
            st.error("Enter a valid number greater than zero for each predictor.")
        else:
            st.session_state.probability = predict(load_model(), inputs)

with result_column:
    with st.container(border=True):
        probability = st.session_state.get("probability")
        if probability is None:
            st.subheader("Predicted probability")
            st.markdown(
                '<div class="result"><p>Enter all five predictors, then select Calculate probability.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            percentage = f"{probability:.2%}"
            displayed_percent = float(percentage[:-1])
            bands = ("Low", "Intermediate", "High")
            band = "Low" if displayed_percent < 11.22 else (
                "Intermediate" if displayed_percent < 75 else "High"
            )
            segments = "".join(
                f'<span class="band-{label.lower()}" aria-current="{str(label == band).lower()}">{label}</span>'
                for label in bands
            )
            st.markdown(
                '<section class="result result-ready">'
                '<h2 class="result-title">Predicted probability</h2>'
                '<div class="result-body">'
                f'<strong>{percentage}</strong>'
                f'<span class="probability-band band-{band.lower()}">{band} predicted probability</span>'
                '<p>Significant hepatic steatosis (MRI-PDFF ≥ 10%)</p>'
                f'<div class="band-scale" aria-label="Exploratory probability bands">{segments}</div>'
                '</div></section>',
                unsafe_allow_html=True,
            )
        st.caption("Research model with single-center internal validation.")
    with st.container(border=True):
        st.subheader("Model interpretation")
        st.caption("Global SHAP importance in the internal validation cohort, shown as mean absolute SHAP values in percentage points.")
        rows = [
            f'<div class="shap-row"><span>{label}</span>'
            f'<span class="shap-track" aria-hidden="true"><span class="shap-fill" style="width:{value / 8 * 100:.2f}%"></span></span>'
            f'<span>{value:.2f}</span></div>'
            for label, value in importance
        ]
        st.markdown("".join(rows), unsafe_allow_html=True)
