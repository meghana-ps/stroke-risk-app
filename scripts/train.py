"""Command-line training pipeline (same steps as the notebook, no plots).

Usage:
    python scripts/train.py --data data/healthcare-dataset-stroke-data.csv --model "Logistic Regression"
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stroke.cleaning import clean  # noqa: E402
from stroke.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH  # noqa: E402
from stroke.data import load_raw, split_xy, stratified_split  # noqa: E402
from stroke.evaluate import bootstrap_ci, metrics_at_threshold  # noqa: E402
from stroke.logging_utils import get_logger  # noqa: E402
from stroke.model import out_of_fold_proba, save_model, select_threshold, tune_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    ap.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--model", default="Logistic Regression",
                    choices=["Logistic Regression", "Random Forest", "Hist Gradient Boosting"])
    ap.add_argument("--n-iter", type=int, default=25)
    args = ap.parse_args()

    log = get_logger("stroke.train", log_file=ROOT / "logs" / "train.log")
    df, _ = clean(load_raw(args.data))
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)

    search = tune_model(args.model, X_tr, y_tr, n_iter=args.n_iter)
    from sklearn.base import clone
    oof = out_of_fold_proba(clone(search.best_estimator_), X_tr, y_tr)
    threshold, _ = select_threshold(y_tr, oof, beta=2)

    proba = search.best_estimator_.predict_proba(X_te)[:, 1]
    metrics = metrics_at_threshold(y_te, proba, threshold)
    _, lo, hi = bootstrap_ci(y_te, proba)
    metrics.update(roc_auc_ci95=[lo, hi], train_positive_rate=float(y_tr.mean()),
                   best_params={k: str(v) for k, v in search.best_params_.items()})
    log.info("Test metrics: %s", json.dumps(metrics, default=float, indent=1))
    save_model(search.best_estimator_, threshold, args.out, metrics, model_name=args.model)


if __name__ == "__main__":
    main()
