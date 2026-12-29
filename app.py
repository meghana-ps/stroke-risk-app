"""Stroke Risk Predictor — Gradio web app (deployed on Render).

Folder layout expected next to this file:
    stroke_model.joblib            full model (all features)      - produced by the notebook
    stroke_model_clinical.joblib   clinical-features-only model   - produced by the notebook
    model_card.json                metrics shown in the Model card tab
    assets/*.png                   evaluation figures
    stroke/                        copy of src/stroke (needed to unpickle the pipelines)
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stroke.baselines import POINTS_SCORE_RULES, adapted_chads_vasc_score  # noqa: E402
from stroke.config import AGE_BINS, AGE_LABELS  # noqa: E402
from stroke.model import load_model, predict_risk  # noqa: E402
from stroke.quality import consistency_checks  # noqa: E402

FULL = load_model(HERE / "stroke_model.joblib")
CLIN_PATH = HERE / "stroke_model_clinical.joblib"
CLINICAL = load_model(CLIN_PATH) if CLIN_PATH.exists() else None
CARD_PATH = HERE / "model_card.json"
CARD = json.loads(CARD_PATH.read_text()) if CARD_PATH.exists() else {}
ASSETS = HERE / "assets"
POINTS_RATE = {int(r["points"]): r for r in CARD.get("points_table", [])}
COVERAGE = {(r["age_group"], int(r["hypertension"]), int(r["heart_disease"])): r
            for r in CARD.get("coverage", [])}
MIN_SUPPORT = 30   # fewer training patients than this -> show an extrapolation warning

DISCLAIMER = (
    "Educational demo only — not a medical device. Trained on a small public Kaggle dataset of "
    "unknown provenance; it must not be used for diagnosis or treatment decisions. If you notice "
    "stroke symptoms (face drooping, arm weakness, speech difficulty), call emergency services immediately."
)

CSS = """
/* System font everywhere (the theme's web font looked odd); !important so Gradio's light AND
   dark-mode styles cannot override the colours of our own cards. */
.gradio-container, .gradio-container * {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;}
.app-header {padding: 22px 26px; border-radius: 14px; margin-bottom: 6px;
  background: linear-gradient(120deg, #1e3a8a 0%, #4338ca 55%, #6d28d9 100%);}
.app-header h1, .app-header p {color: #ffffff !important; margin: 0;}
.app-header h1 {font-size: 1.7rem !important; margin-bottom: 4px;}
.app-header p {opacity: .9; font-size: .95rem;}
.disclaimer {background: #fff7ed; border: 1px solid #fdba74; border-radius: 10px; padding: 10px 14px; font-size: .85rem;}
.disclaimer, .disclaimer * {color: #7c2d12 !important;}
.result-main {border-radius: 14px; padding: 20px 22px; border: 1px solid #e5e7eb; background: #ffffff;}
.result-main, .result-main *, .cmp-card, .cmp-card * {color: #111827 !important;}
.result-main p {margin: 8px 0 0 0;}
.result-main .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; color: #6b7280 !important;}
.result-main .big {font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 4px 0;}
.result-main .badge {display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem;}
.result-main .badge.high {background: #fee2e2; color: #991b1b !important;}
.result-main .badge.low {background: #dcfce7; color: #166534 !important;}
.pbar {position: relative; height: 12px; border-radius: 6px; margin: 14px 0 4px 0;
  background: linear-gradient(90deg, #22c55e 0%, #eab308 60%, #ef4444 100%);}
.pbar .marker {position: absolute; top: -5px; width: 4px; height: 22px; background: #111827; border-radius: 2px;}
.result-main .pbar-legend {display: flex; justify-content: space-between; font-size: .75rem;}
.result-main .pbar-legend span {color: #6b7280 !important;}
.result-main .note {font-size: .8rem; color: #4b5563 !important; margin-top: 10px;}
.result-main .warn {background: #fef3c7; border: 1px solid #f59e0b; border-radius: 10px;
  padding: 10px 12px; font-size: .85rem; margin-top: 12px; color: #78350f !important;}
.result-main .warn * {color: #78350f !important;}
.cmp-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px;}
.cmp-card {border: 1px solid #e5e7eb; border-radius: 12px; padding: 14px; background: #f9fafb;}
.cmp-card h4 {margin: 0 0 6px 0; font-size: .9rem; font-weight: 600;}
.cmp-card .val {font-size: 1.5rem; font-weight: 700;}
.cmp-card .sub {font-size: .8rem; color: #4b5563 !important;}
.cmp-note {font-size: .8rem; margin-top: 10px; opacity: .8;}
@media (max-width: 800px) {.cmp-grid {grid-template-columns: 1fr;}}
"""


# ----------------------------------------------------------------------------- logic
def build_row(gender, age, hypertension, heart_disease, ever_married, work_type,
              residence_type, avg_glucose_level, bmi_known, bmi, smoking_status) -> pd.DataFrame:
    return pd.DataFrame([{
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


def input_warnings(row: pd.DataFrame) -> list[str]:
    """Data-quality checks applied to the user's input: implausible combinations and
    combinations the training data barely covers (the model is extrapolating there)."""
    warnings = [f"Unusual combination: {rule}." for rule, n in consistency_checks(row).items()
                if n and "non-integer" not in rule]
    r = row.iloc[0]
    band = str(pd.cut([r["age"]], AGE_BINS, labels=AGE_LABELS)[0])
    if COVERAGE:
        cov = COVERAGE.get((band, int(r["hypertension"]), int(r["heart_disease"])))
        n, k = (cov["patients"], cov["strokes"]) if cov else (0, 0)
        if n < MIN_SUPPORT:
            hx = " and ".join(name for name, v in [("hypertension", r["hypertension"]),
                                                   ("heart disease", r["heart_disease"])] if v) or "neither condition"
            warnings.append(
                f"Low data support: only <b>{n}</b> training patients were aged {band} with {hx} "
                f"({k} had a stroke). The model has almost nothing to learn from for this profile, so the "
                "estimate is an extrapolation and mostly reflects age — treat it with caution.")
    return warnings


def assess(row: pd.DataFrame) -> dict:
    """All scores for one patient (pure function, no UI)."""
    out = {"full": predict_risk(FULL, row).iloc[0].to_dict(), "warnings": input_warnings(row)}
    if CLINICAL is not None:
        out["clinical"] = predict_risk(CLINICAL, row).iloc[0].to_dict()
    # Headline = clinical-features-only model: same cross-validated performance as the
    # all-features model, without socio-demographic proxies (notebook section 7.4).
    out["primary"] = out.get("clinical", out["full"])
    pts = int(adapted_chads_vasc_score(row).iloc[0])
    out["points"] = {"score": pts, "observed_rate": POINTS_RATE.get(pts, {}).get("stroke_rate")}
    return out


def _risk(res: dict) -> float:
    return res.get("calibrated_probability", res["stroke_probability"])


def main_card_html(res: dict, warnings: list[str] = ()) -> str:
    risk = _risk(res)
    pct = res.get("risk_percentile")
    flag = bool(res["high_risk"])
    badge = ('<span class="badge high">Flagged for screening</span>' if flag
             else '<span class="badge low">Below screening threshold</span>')
    pct_html = ""
    if pct is not None:
        pos = min(max(pct, 1), 99)
        pct_html = (f'<div class="pbar"><div class="marker" style="left: calc({pos:.1f}% - 2px);"></div></div>'
                    '<div class="pbar-legend"><span>lower risk</span><span>higher risk</span></div>'
                    f'<p style="margin:8px 0 0 0;">Higher risk score than <b>{pct:.0f}%</b> of patients '
                    'in the training data.</p>')
    label = "Estimated stroke risk (calibrated)" if "calibrated_probability" in res else "Model score"
    return (f'<div class="result-main"><div class="label">{label}</div>'
            f'<div class="big">{risk:.1%}</div>{badge}{pct_html}'
            f'<p class="note">Screening threshold tuned for recall (F2): most flagged people will '
            f'<b>not</b> have a stroke — a flag means "worth a closer look".</p>'
            + "".join(f'<div class="warn">⚠️ {w}</div>' for w in warnings) + '</div>')


def comparison_html(scores: dict) -> str:
    def model_card(title, res):
        if res is None:
            return f'<div class="cmp-card"><h4>{title}</h4><div class="sub">Model not available.</div></div>'
        flag = "flagged" if res["high_risk"] else "not flagged"
        pct = res.get("risk_percentile")
        pct_txt = f" · {pct:.0f}th percentile" if pct is not None else ""
        return (f'<div class="cmp-card"><h4>{title}</h4><div class="val">{_risk(res):.1%}</div>'
                f'<div class="sub">{flag}{pct_txt}</div></div>')

    p = scores["points"]
    rate = (f'{p["observed_rate"]:.1%} of training patients with this score had a stroke '
            '(an average over all ages — mostly older patients)'
            if p["observed_rate"] is not None else "")
    points_card = (f'<div class="cmp-card"><h4>Adapted clinical points score</h4>'
                   f'<div class="val">{p["score"]} / 6</div><div class="sub">{rate}</div></div>')
    return ('<div class="cmp-grid">'
            + model_card("ML model — clinical features (headline)", scores.get("clinical"))
            + model_card("ML model — all features", scores["full"])
            + points_card + "</div>"
            '<p class="cmp-note">The clinical-only model ignores marital status, work type and residence, which '
            'mostly act as proxies for age. The points score is a transparent rule adapted from '
            'CHA\u2082DS\u2082-VASc using available proxies — it is not a validated clinical score.</p>')


def predict(*inputs):
    scores = assess(build_row(*inputs))
    return main_card_html(scores["primary"], scores["warnings"]), comparison_html(scores)


# ----------------------------------------------------------------------------- model card content
def _fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def model_card_markdown() -> str:
    if not CARD:
        return "Model card not available (model_card.json missing)."
    m, c, d = CARD["test_metrics"], CARD.get("clinical_metrics", {}), CARD["data"]
    bench = {r["model"]: r for r in CARD.get("benchmark", [])}
    clin_b = next((r for k, r in bench.items() if "clinical only" in k), None)

    def ci(r, key):
        return f"{_fmt(r[key])} ({_fmt(r[key + '_ci_low'])}–{_fmt(r[key + '_ci_high'])})" if r else "–"

    full_b = next((r for k, r in bench.items() if "all features" in k), None)
    caught = lambda x: f"{_fmt(x.get('recall_sensitivity', float('nan')), 2)} ({x.get('tp', '–')} of {x.get('tp', 0) + x.get('fn', 0)})" if x else "–"
    return f"""
### {CARD['model_name']} — held-out test set
Trained on {d['n_train']:,} patients, evaluated once on {d['n_test']:,} unseen patients
({d['n_test_positives']} strokes, {d['stroke_rate']:.1%} prevalence). The app's headline uses the
**clinical-features-only** model: it matched the all-features model in cross-validation without relying on
marital status, work type or residence (proxies for age).

| Metric (95% CI) | Clinical features (headline) | All features |
|---|---|---|
| ROC-AUC | {ci(clin_b, 'roc_auc')} | {ci(full_b, 'roc_auc')} |
| PR-AUC (no-skill {d['stroke_rate']:.3f}) | {ci(clin_b, 'pr_auc')} | {ci(full_b, 'pr_auc')} |
| Decision threshold (raw score) | {_fmt(CARD.get('threshold_clinical', float('nan')))} | {_fmt(CARD['threshold'])} |
| Recall — strokes caught | {caught(c)} | {caught(m)} |
| Specificity | {_fmt(c.get('specificity', float('nan')), 2)} | {_fmt(m['specificity'], 2)} |
| Precision (PPV) | {_fmt(c.get('precision_ppv', float('nan')), 2)} | {_fmt(m['precision_ppv'], 2)} |
| Brier score: raw → calibrated | {_fmt(c.get('brier', float('nan')))} → {_fmt(c.get('brier_calibrated', float('nan')))} | {_fmt(m['brier'])} → {_fmt(m['brier_calibrated'])} |

**Design choices:** test set used once for final reporting; imputation/encoding inside the pipeline (no leakage);
monotonic constraints (risk never falls when age, glucose, hypertension or heart disease rise); threshold chosen on
out-of-fold training predictions to maximise F2; Platt calibration fit on out-of-fold scores.
"""


def table(records, columns, rename) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)[columns].rename(columns=rename)
    return df.round(3)


FIGURES = [
    ("16_baselines_roc_pr", "ROC and precision-recall curves: ML models vs age alone vs points score"),
    ("12_confusion_matrix", "Confusion matrix at the chosen threshold"),
    ("17_calibration_before_after", "Calibration before and after Platt scaling"),
    ("10_threshold_tradeoff", "Threshold choice (out-of-fold, training data)"),
    ("14_permutation_importance", "Permutation importance — which inputs matter"),
    ("15_data_quality_impact", "Effect of injected data errors and label noise on performance"),
]

LIMITATIONS = """
### Limitations
- Only ~50 strokes in the test set: confidence intervals are wide and subgroup results are unstable.
- The dataset's origin is undocumented; results do not transfer to real clinical populations.
- Age dominates the predictions; blood pressure, atrial fibrillation and cholesterol are not available.
- Cross-sectional data: the model estimates association, not a time-bound future risk.
"""


# ----------------------------------------------------------------------------- UI
SYSTEM_FONT = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                       font=SYSTEM_FONT, font_mono=["ui-monospace", "Menlo", "monospace"])

with gr.Blocks(title="Stroke Risk Predictor") as demo:
    gr.HTML('<div class="app-header"><h1>Stroke Risk Predictor</h1>'
            '<p>Data-quality-first machine-learning pipeline · calibrated risk · clinical baselines</p></div>')
    gr.HTML(f'<div class="disclaimer">{DISCLAIMER}</div>')

    with gr.Tabs():
        with gr.Tab("Risk assessment"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    with gr.Group():
                        gr.Markdown("**Patient profile**")
                        with gr.Row():
                            gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
                            age = gr.Slider(0, 100, value=55, step=1, label="Age (years)")
                        with gr.Row():
                            ever_married = gr.Radio(["Yes", "No"], value="Yes", label="Ever married")
                            residence_type = gr.Radio(["Urban", "Rural"], value="Urban", label="Residence")
                        work_type = gr.Dropdown(["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                                                value="Private", label="Work type")
                    with gr.Group():
                        gr.Markdown("**Medical history**")
                        with gr.Row():
                            hypertension = gr.Radio(["No", "Yes"], value="No", label="Hypertension")
                            heart_disease = gr.Radio(["No", "Yes"], value="No", label="Heart disease")
                        smoking_status = gr.Dropdown(["never smoked", "formerly smoked", "smokes", "Unknown"],
                                                     value="never smoked", label="Smoking status")
                    with gr.Group():
                        gr.Markdown("**Measurements**")
                        avg_glucose_level = gr.Slider(50, 300, value=100, step=1,
                                                      label="Average glucose level (mg/dL)")
                        with gr.Row():
                            bmi_known = gr.Checkbox(value=True, label="BMI known")
                            bmi = gr.Slider(10, 70, value=27, step=0.1, label="BMI")
                    btn = gr.Button("Assess risk", variant="primary", size="lg")
                with gr.Column(scale=6):
                    main_out = gr.HTML('<div class="result-main"><div class="label">Result</div>'
                                       '<p>Fill in the profile and click <b>Assess risk</b>, or pick an example below.</p></div>')
                    cmp_out = gr.HTML()

            inputs = [gender, age, hypertension, heart_disease, ever_married, work_type,
                      residence_type, avg_glucose_level, bmi_known, bmi, smoking_status]
            btn.click(predict, inputs=inputs, outputs=[main_out, cmp_out])
            gr.Examples(
                label="Example patients",
                examples=[
                    ["Male", 78, "Yes", "Yes", "Yes", "Private", "Urban", 228, True, 32, "formerly smoked"],
                    ["Female", 34, "No", "No", "Yes", "Govt_job", "Rural", 88, True, 23, "never smoked"],
                    ["Female", 67, "Yes", "No", "Yes", "Self-employed", "Rural", 190, False, 27, "Unknown"],
                ],
                inputs=inputs,
            )

        with gr.Tab("Model card & evaluation"):
            gr.Markdown(model_card_markdown())
            gr.Markdown("### Benchmark on the test set")
            gr.Dataframe(value=table(CARD.get("benchmark", []),
                                     ["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high",
                                      "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high"],
                                     {"model": "Model", "roc_auc": "ROC-AUC", "roc_auc_ci_low": "CI low",
                                      "roc_auc_ci_high": "CI high", "pr_auc": "PR-AUC",
                                      "pr_auc_ci_low": "CI low ", "pr_auc_ci_high": "CI high "}),
                         interactive=False)
            gr.Markdown("### Clinical features only vs all features (5-fold CV, training data)")
            gr.Dataframe(value=table(CARD.get("clinical_vs_all_cv", []),
                                     ["model", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_roc_auc_std"],
                                     {"model": "Model", "cv_pr_auc_mean": "PR-AUC", "cv_pr_auc_std": "± std",
                                      "cv_roc_auc_mean": "ROC-AUC", "cv_roc_auc_std": "± std "}),
                         interactive=False)
            gr.Markdown("### Calibration (test set)")
            gr.Dataframe(value=table(CARD.get("calibration", []),
                                     ["method", "brier_score", "mean_predicted_risk", "observed_stroke_rate"],
                                     {"method": "Method", "brier_score": "Brier score",
                                      "mean_predicted_risk": "Mean predicted risk",
                                      "observed_stroke_rate": "Observed stroke rate"}),
                         interactive=False)
            gr.Markdown("### Adapted clinical points score\n" + "\n".join(
                f"- {item}: **+{pts}**" for item, pts in POINTS_SCORE_RULES))
            for i in range(0, len(FIGURES), 2):
                with gr.Row():
                    for name, caption in FIGURES[i:i + 2]:
                        path = ASSETS / f"{name}.png"
                        if path.exists():
                            gr.Image(value=str(path), label=caption, interactive=False)
            gr.Markdown(LIMITATIONS)

if __name__ == "__main__":
    # Render sets $PORT and needs the app to listen on all interfaces.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=THEME, css=CSS)
