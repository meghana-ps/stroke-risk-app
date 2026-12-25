"""Gradio front-end for the stroke-risk model (works on Render and Hugging Face).

Folder layout expected:
    app.py
    requirements.txt
    stroke_model.joblib      <- produced by the notebook
    stroke/                  <- copy of src/stroke (needed to unpickle the pipeline)
"""
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stroke.model import load_model, predict_risk  # noqa: E402

BUNDLE = load_model(HERE / "stroke_model.joblib")
THRESHOLD = BUNDLE["threshold"]
METRICS = BUNDLE.get("metrics", {})
BASE_RATE = METRICS.get("train_positive_rate", 0.049)

DISCLAIMER = (
    "**Educational demo only — not a medical device.** Trained on a small public Kaggle "
    "dataset of unknown provenance. It must not be used for diagnosis or treatment "
    "decisions. If you have stroke symptoms (face drooping, arm weakness, speech "
    "difficulty), call emergency services immediately."
)


def predict(gender, age, hypertension, heart_disease, ever_married, work_type,
            residence_type, avg_glucose_level, bmi_known, bmi, smoking_status):
    row = pd.DataFrame([{
        "age": float(age),
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": float(bmi) if bmi_known and bmi is not None else np.nan,
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "gender": gender,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "smoking_status": smoking_status,
    }])
    res = predict_risk(BUNDLE, row).iloc[0]
    p = float(res["stroke_probability"])
    flag = bool(res["high_risk"])
    verdict = "HIGH-RISK flag" if flag else "Below flag threshold"
    text = (
        f"### {verdict}\n"
        f"- Model score: **{p:.1%}** (decision threshold {THRESHOLD:.1%})\n"
        f"- Stroke rate in the training data: {BASE_RATE:.1%}\n\n"
        "The threshold was tuned to favour *recall* (catching strokes) over precision, so "
        "most flagged people will **not** have a stroke — a flag means 'worth screening', "
        "not 'will have a stroke'.\n\n"
        "Note: models trained with class weighting produce scores that rank risk well but "
        "overstate absolute probability; treat the score as a relative ranking."
    )
    return {"Stroke risk score": p}, text


with gr.Blocks(title="Stroke Risk Predictor") as demo:
    gr.Markdown("# Stroke Risk Predictor\nData-quality-focused ML project — "
                f"model: **{BUNDLE.get('model_name', 'classifier')}**")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
            age = gr.Slider(0, 100, value=55, step=1, label="Age (years)")
            hypertension = gr.Radio(["No", "Yes"], value="No", label="Hypertension")
            heart_disease = gr.Radio(["No", "Yes"], value="No", label="Heart disease")
            ever_married = gr.Radio(["Yes", "No"], value="Yes", label="Ever married")
            work_type = gr.Dropdown(["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                                    value="Private", label="Work type")
        with gr.Column():
            residence_type = gr.Radio(["Urban", "Rural"], value="Urban", label="Residence type")
            avg_glucose_level = gr.Slider(50, 300, value=100, step=1, label="Average glucose level (mg/dL)")
            bmi_known = gr.Checkbox(value=True, label="BMI known")
            bmi = gr.Slider(10, 70, value=27, step=0.1, label="BMI")
            smoking_status = gr.Dropdown(["never smoked", "formerly smoked", "smokes", "Unknown"],
                                         value="never smoked", label="Smoking status")
            btn = gr.Button("Predict", variant="primary")
    with gr.Row():
        label_out = gr.Label(label="Model output")
        text_out = gr.Markdown()

    inputs = [gender, age, hypertension, heart_disease, ever_married, work_type,
              residence_type, avg_glucose_level, bmi_known, bmi, smoking_status]
    btn.click(predict, inputs=inputs, outputs=[label_out, text_out])
    gr.Examples(
        examples=[
            ["Male", 78, "Yes", "Yes", "Yes", "Private", "Urban", 228, True, 32, "formerly smoked"],
            ["Female", 34, "No", "No", "Yes", "Govt_job", "Rural", 88, True, 23, "never smoked"],
            ["Female", 67, "Yes", "No", "Yes", "Self-employed", "Rural", 190, False, 27, "Unknown"],
        ],
        inputs=inputs,
    )
    with gr.Accordion("Model card (test-set performance)", open=False):
        gr.JSON(value=METRICS)

if __name__ == "__main__":
    # Render sets $PORT and needs the app to listen on all interfaces.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
