"""Evaluation metrics, bootstrap confidence intervals, plots and subgroup analysis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)


def metrics_at_threshold(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-free (ROC-AUC, PR-AUC, Brier) and threshold-dependent metrics."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision_ppv": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": float((y_pred == y_true).mean()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def bootstrap_ci(y_true, proba, metric=roc_auc_score, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI. Important here: the test set has only ~50
    positive cases, so point estimates alone overstate certainty."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, proba)), float(lo), float(hi)


def paired_bootstrap_diff(y_true, proba_a, proba_b, metric=roc_auc_score, n_boot: int = 1000,
                          alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Difference metric(a) - metric(b) with a paired percentile bootstrap CI.
    Both scores are resampled on the SAME patients, so the CI reflects the
    difference between models, not the noise of each one separately."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y_true), np.asarray(proba_a), np.asarray(proba_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, a) - metric(y, b)), float(lo), float(hi)


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_roc_pr(y_true, probas: dict, save_path=None):
    """ROC and Precision-Recall curves for several models side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax2.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    base = float(np.mean(y_true))
    ax2.axhline(base, color="k", ls="--", lw=1, label=f"No-skill ({base:.3f})")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    fig.tight_layout(); _save(fig, save_path)
    return fig


def plot_confusion(y_true, proba, threshold, title="", save_path=None):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["No stroke", "Stroke"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title or f"Confusion matrix (threshold={threshold:.3f})")
    fig.tight_layout(); _save(fig, save_path)
    return fig


def plot_calibration(y_true, probas: dict, n_bins: int = 10, save_path=None):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in probas.items():
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed stroke rate", title="Calibration")
    ax.legend(fontsize=8); fig.tight_layout(); _save(fig, save_path)
    return fig


def plot_threshold_tradeoff(table: pd.DataFrame, chosen: float, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["threshold"], table["precision"], label="Precision")
    ax.plot(table["threshold"], table["recall"], label="Recall")
    fcol = [c for c in table.columns if c.startswith("f")][0]
    ax.plot(table["threshold"], table[fcol], label=fcol.upper())
    ax.axvline(chosen, color="k", ls="--", lw=1, label=f"Chosen = {chosen:.3f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Threshold trade-off (out-of-fold, train)")
    ax.legend(); fig.tight_layout(); _save(fig, save_path)
    return fig


def subgroup_report(X: pd.DataFrame, y_true, proba, threshold: float, group_col: str) -> pd.DataFrame:
    """Per-group performance to check the model works comparably across groups."""
    df = pd.DataFrame({"group": X[group_col].values, "y": np.asarray(y_true),
                       "p": np.asarray(proba)})
    rows = []
    for g, d in df.groupby("group", observed=True):
        pred = (d["p"] >= threshold).astype(int)
        rows.append({
            group_col: g, "n": len(d), "positives": int(d["y"].sum()),
            "recall": recall_score(d["y"], pred, zero_division=0) if d["y"].sum() else np.nan,
            "precision": precision_score(d["y"], pred, zero_division=0),
            "flag_rate": pred.mean(),
            "roc_auc": roc_auc_score(d["y"], d["p"]) if d["y"].nunique() == 2 else np.nan,
        })
    return pd.DataFrame(rows).set_index(group_col)


def permutation_importance_table(pipeline, X, y, n_repeats: int = 20, seed: int = 0,
                                 scoring: str = "average_precision") -> pd.DataFrame:
    """Model-agnostic importance on raw input columns: how much PR-AUC drops
    when one feature is shuffled."""
    r = permutation_importance(pipeline, X, y, n_repeats=n_repeats, random_state=seed,
                               scoring=scoring, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))
