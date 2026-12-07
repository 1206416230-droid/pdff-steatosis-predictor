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


st.set_page_config(page_title="肝脂肪变概率估算", layout="centered")
st.title("肝脂肪变概率估算")
st.write("输入五项指标，估算 MRI-PDFF ≥ 10% 的概率。")
st.caption("研究模型，经单中心内部验证。")
model = load_model()

fields = [
    ("whtr", "腰围身高比", "腰围 ÷ 身高，两者使用相同单位。"),
    ("alt", "丙氨酸氨基转移酶 ALT（U/L）", None),
    ("tg", "甘油三酯 TG（mmol/L）", None),
    ("ldl", "低密度脂蛋白胆固醇 LDL-C（mmol/L）", None),
    ("fasting_insulin", "空腹胰岛素（μIU/mL）", None),
]

with st.form("prediction"):
    inputs = {
        key: st.number_input(label, min_value=0.0, value=None, format="%.4f", help=help_text)
        for key, label, help_text in fields
    }
    submitted = st.form_submit_button("估算概率", type="primary")

if submitted:
    if any(value is None or not math.isfinite(value) or value <= 0 for value in inputs.values()):
        st.error("请为五项指标填写大于 0 的有效数值。")
    else:
        st.metric("MRI-PDFF ≥ 10% 的模型估算概率", f"{predict(model, inputs):.1%}")
