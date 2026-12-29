# Stroke Risk Predictor — deployed app

**Live demo:** https://stroke-risk-app-377f.onrender.com
*(hosted on Render's free tier: the first load after 15 minutes of inactivity takes about a minute)*

**Full project (code, tests, notebook):** <ADD LINK TO YOUR stroke-prediction REPOSITORY>

> Educational demo only — not a medical device. Trained on a public Kaggle dataset of unknown provenance.
> Do not use it for diagnosis or treatment decisions.

## What the app does
- **Risk assessment tab:** enter a patient profile and get
  - a calibrated stroke-risk estimate and a screening flag (threshold tuned for recall),
  - a risk percentile ("higher risk score than X% of patients in the training data"),
  - a side-by-side comparison: clinical-features model (headline), all-features model and a transparent
    points score adapted from CHA2DS2-VASc,
  - warnings when the input is implausible or when the training data has fewer than 30 similar patients.
- **Model card & evaluation tab:** test-set metrics with 95% confidence intervals, benchmark against age alone,
  calibration results and the evaluation charts.

## Contents of this repository
| File / folder | Purpose |
|---|---|
| `app.py` | Gradio web app |
| `stroke_model.joblib` | Final model, all features (pipeline + threshold + calibrator) |
| `stroke_model_clinical.joblib` | Same model without socio-demographic proxies (headline in the app) |
| `model_card.json` | Metrics shown in the Model card tab |
| `assets/` | Evaluation figures |
| `stroke/` | The project's Python package, needed to load the pipelines |
| `requirements.txt` | Pinned versions (must match the training environment) |

## Deployment (Render)
- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`
- Environment variable: `PYTHON_VERSION=3.10.19` (the pinned packages do not build on newer Python versions)

## Key results (held-out test set: 1,022 patients, 50 strokes)
| Metric | Value |
|---|---|
| ROC-AUC (95% CI) | 0.826 (0.761–0.884) |
| PR-AUC (95% CI) / no-skill | 0.219 (0.143–0.333) / 0.049 |
| Strokes caught at the chosen threshold | 39 of 50 (recall 0.78) |
| Age alone, for comparison | ROC-AUC 0.835 |
