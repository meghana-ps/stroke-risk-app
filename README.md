# Stroke Risk Prediction — a data-quality-first ML pipeline

End-to-end machine-learning project on the Kaggle
[Stroke Prediction dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset):
data-quality assessment, controlled error-injection experiments, a leakage-safe pipeline, a calibrated and
monotonic model, honest benchmarking, and a deployed web app.

**Live demo:** https://stroke-risk-app-377f.onrender.com (Render free tier: about a minute to wake up)
**App repository:** <ADD LINK TO stroke-risk-app> · **Report:** <ADD LINK OR "submitted via Canvas">

## Highlights
- **Data quality as an experiment.** Realistic errors are injected with known ground truth: all 1,432
  rule-detectable errors were detected and repaired. A cross-validated experiment then measures how each
  error type, and each cleaning choice, changes model performance.
- **A cleaning rule can damage the data.** Turning implausible values into NaN lowered PR-AUC by up to 26%,
  because it created fake "BMI missing" patients and diluted a genuinely predictive signal (BMI-missing
  patients have a 19.9% stroke rate vs 4.3%). The pipeline clips BMI instead.
- **Label noise is the hardest error:** 10% flipped labels cut ROC-AUC from 0.841 to 0.802, and no rule can detect it.
- **Honest benchmarking.** Age alone (ROC-AUC 0.835) matches the ML model (0.826); marital status is pure
  confounding by age. On this data, performance is limited by the data, not the algorithm.
- **Rare outcome handled properly.** 4.9% prevalence: PR-AUC as the main metric, class weights, F2 threshold from
  out-of-fold predictions, bootstrap confidence intervals, Platt calibration (mean predicted risk 28.8% → 4.8%,
  observed 4.9%).
- **Domain knowledge in the model.** Monotonic constraints (risk never falls when age, glucose, hypertension or
  heart disease rise), verified by behavioural tests.
- **Engineering.** Python package with 10 modules, 40 pytest tests (unit + behavioural), central config,
  logging, CLI training script, versioned model bundles, pinned environment, deployed on Render.

## Results (held-out test set: 1,022 patients, 50 strokes)
| Metric | Value |
|---|---|
| Model | Histogram Gradient Boosting, class-weighted, monotonic constraints |
| ROC-AUC (95% CI) | 0.826 (0.761–0.884) |
| PR-AUC (95% CI) / no-skill | 0.219 (0.143–0.333) / 0.049 |
| Recall at F2 threshold | 0.78 (39 of 50 strokes) |
| Specificity / precision | 0.78 / 0.16 |
| Brier score raw → calibrated | 0.158 → 0.042 |
| Age alone (baseline) | ROC-AUC 0.835 |

![ML model vs age alone vs points score (test set)](reports/figures/16_baselines_roc_pr.png)

## Repository layout
```
src/stroke/          package: config, logging, data, quality, cleaning, features, model, evaluate, baselines
tests/               40 pytest tests (unit + behavioural)
notebooks/           stroke_prediction.ipynb — self-contained, runs everything including the tests
scripts/train.py     command-line training
deploy/app/app.py    Gradio app (deployed from the stroke-risk-app repository)
reports/figures/     figures produced by the notebook
reports/metrics.json final test metrics
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download healthcare-dataset-stroke-data.csv from Kaggle into data/
pytest                                               # 40 tests
jupyter notebook notebooks/stroke_prediction.ipynb   # Restart & Run All
```
Tested with Python 3.10.19, scikit-learn 1.7.2, pandas 2.1.4, numpy 1.26.4.

## Limitations
Only 50 strokes in the test set (wide intervals); undocumented data provenance; no blood pressure,
atrial-fibrillation or cholesterol data; almost no young patients with several conditions. Educational project,
not a medical device.
