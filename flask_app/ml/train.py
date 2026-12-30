"""Train LR, RF, XGB, and ANN models for Donor Selection & Multi-Organ Prediction.

Generates:
  - artifacts/eda_summary.json & artifacts/plots/eda/*.png
  - artifacts/models/<task>/<mode>/{preprocessor.pkl, LR.pkl, RF.pkl, XGB.pkl, ANN.pkl, ...}
  - artifacts/plots/<task>/<mode>/*.png (ROC, PR, CM, comparison, global SHAP)
  - artifacts/sample_cases.json
  - artifacts/metadata.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from .config import (
    ALWAYS_EXCLUDED,
    ARTIFACTS_DIR,
    DATA_PATH,
    EDA_PLOTS_DIR,
    MODEL_LABELS,
    MODEL_NAMES,
    MODELS_DIR,
    MODES,
    PLOTS_DIR,
    RANDOM_STATE,
    REFERRAL_ADDITIONAL_EXCLUDED,
    TASKS,
    get_feature_spec,
    prettify_encoded_feature,
)
from .data_prep import (
    build_preprocessor,
    compute_eda_summary,
    engineer_features_and_targets,
    load_raw_orchid,
    stratified_split,
)

# Consistent visual theme
PALETTE = {
    "LR": "#2563eb",
    "RF": "#0d9488",
    "XGB": "#7c3aed",
    "ANN": "#d97706",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def _create_models():
    return {
        "LR": LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "RF": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGB": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ANN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=35,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=RANDOM_STATE,
        ),
    }


def _find_optimal_f1_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_val, y_val_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresh[best_idx], 0.01, 0.99))


def _evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / max(tn + fp, 1)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_shap_matrix(model_name: str, model, X_eval: np.ndarray, X_bg: np.ndarray):
    """Compute SHAP values (log-odds or probability margin) robustly across versions.

    Returns (shap_values_2d, base_value_float, space_label).
    """
    if model_name == "XGB":
        # Try shap.TreeExplainer first; fall back to exact native XGBoost TreeSHAP
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_eval)
            ev = explainer.expected_value
            if isinstance(sv, list):
                sv = sv[1]
            if isinstance(ev, (list, np.ndarray)):
                ev = float(np.ravel(ev)[-1])
            return np.asarray(sv, dtype=float), float(ev), "log-odds"
        except Exception:
            dmat = xgb.DMatrix(X_eval)
            contribs = model.get_booster().predict(dmat, pred_contribs=True)
            sv = contribs[:, :-1]
            ev = float(np.mean(contribs[:, -1]))
            return np.asarray(sv, dtype=float), ev, "log-odds"

    if model_name == "RF":
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_eval, check_additivity=False)
        ev = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
            ev = float(np.ravel(ev)[1])
        elif getattr(sv, "ndim", 0) == 3:
            sv = sv[:, :, 1]
            ev = float(np.ravel(ev)[1])
        else:
            ev = float(np.ravel(ev)[0])
        return np.asarray(sv, dtype=float), float(ev), "probability"

    if model_name == "LR":
        explainer = shap.LinearExplainer(model, X_bg)
        sv = explainer.shap_values(X_eval)
        ev = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
        if isinstance(ev, (list, np.ndarray)):
            ev = float(np.ravel(ev)[-1])
        return np.asarray(sv, dtype=float), float(ev), "log-odds"

    if model_name == "ANN":
        bg_summary = shap.kmeans(X_bg, min(20, len(X_bg)))
        explainer = shap.KernelExplainer(lambda x: model.predict_proba(x)[:, 1], bg_summary)
        sv = explainer.shap_values(X_eval, nsamples=120, silent=True)
        ev = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
        if isinstance(ev, (list, np.ndarray)):
            ev = float(np.ravel(ev)[-1])
        return np.asarray(sv, dtype=float), float(ev), "probability"

    raise ValueError(f"Unsupported model for SHAP: {model_name}")


def _plot_eda(eda: dict) -> dict[str, str]:
    """Generate clean EDA charts and return relative filenames."""
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}

    # 1. Donation funnel
    funnel = eda["funnel"]
    stages = ["Referrals", "Approached", "Authorized", "Procured", "Transplanted", "Multi-Organ (2+)"]
    counts = [
        funnel["referrals"],
        funnel["approached"],
        funnel["authorized"],
        funnel["procured"],
        funnel["transplanted"],
        funnel["multi_organ"],
    ]
    colors = ["#64748b", "#0284c7", "#0d9488", "#059669", "#7c3aed", "#db2777"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.barh(stages[::-1], counts[::-1], color=colors[::-1], height=0.62)
    for bar, c in zip(bars, counts[::-1]):
        pct = c / funnel["referrals"] * 100
        ax.text(
            bar.get_width() + funnel["referrals"] * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{c:,}  ({pct:.1f}%)",
            va="center",
            fontsize=9.5,
            color="#0f172a",
            fontweight="bold",
        )
    ax.set_xlim(0, funnel["referrals"] * 1.24)
    ax.set_xlabel("Number of Records")
    ax.set_title("ORCHID Donation & Multi-Organ Transplantation Funnel", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    p = EDA_PLOTS_DIR / "donation_funnel.png"
    _save_fig(p)
    paths["donation_funnel"] = "plots/eda/donation_funnel.png"

    # 2. Organ outcomes stacked bar
    organs = eda["organ_stats"]
    names = [o["organ"] for o in organs][::-1]
    tx = np.array([o["transplanted"] for o in organs][::-1])
    nottx = np.array([o["recovered_not_tx"] for o in organs][::-1])
    res = np.array([o["research"] for o in organs][::-1])
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.barh(names, tx, label="Transplanted", color="#0d9488", height=0.62)
    ax.barh(names, nottx, left=tx, label="Recovered, Not Transplanted", color="#f59e0b", height=0.62)
    ax.barh(names, res, left=tx + nottx, label="Recovered for Research", color="#6366f1", height=0.62)
    for idx, (t, n, r) in enumerate(zip(tx, nottx, res)):
        ax.text(t + n + r + 120, idx, f"{t:,} tx", va="center", fontsize=8.8, color="#0f172a")
    ax.set_xlim(0, max(tx + nottx + res) * 1.18)
    ax.set_xlabel("Recorded Organ Outcomes (Out of 133,101 Referrals)")
    ax.set_title("Individual Organ Outcomes in ORCHID Dataset", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, edgecolor="#e2e8f0")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    p = EDA_PLOTS_DIR / "organ_outcomes.png"
    _save_fig(p)
    paths["organ_outcomes"] = "plots/eda/organ_outcomes.png"

    # 3. Organ count distribution (0..8, excluding 0 in inset/annotation or log scale)
    dist = eda["organ_count_dist"]
    xs = [d["organs"] for d in dist]
    ys = [d["count"] for d in dist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bar_cols = ["#94a3b8" if x == 0 else ("#f59e0b" if x == 1 else "#0d9488") for x in xs]
    ax1.bar(xs, ys, color=bar_cols, width=0.68)
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xlabel("Transplanted Organs per Referral")
    ax1.set_ylabel("Count (Log Scale)")
    ax1.set_title("All Referrals (Log Scale)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    xs_pos = [x for x in xs if x >= 1]
    ys_pos = [y for x, y in zip(xs, ys) if x >= 1]
    cols_pos = ["#f59e0b" if x == 1 else "#0d9488" for x in xs_pos]
    bars = ax2.bar(xs_pos, ys_pos, color=cols_pos, width=0.68)
    for b, y in zip(bars, ys_pos):
        ax2.text(b.get_x() + b.get_width() / 2, y + 40, f"{y:,}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xs_pos)
    ax2.set_ylim(0, max(ys_pos) * 1.18)
    ax2.set_xlabel("Transplanted Organs per Donor")
    ax2.set_ylabel("Donor Count")
    ax2.set_title("Transplanted Donors Only (Teal = Multi-Organ 2+)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    p = EDA_PLOTS_DIR / "organ_count_dist.png"
    _save_fig(p)
    paths["organ_count_dist"] = "plots/eda/organ_count_dist.png"

    # 4. Yearly trends
    yrs = [y["year"] for y in eda["yearly"]]
    refs = [y["referrals"] for y in eda["yearly"]]
    proc_r = [y["procured_rate_pct"] for y in eda["yearly"]]
    mo_r = [y["multi_organ_rate_pct"] for y in eda["yearly"]]
    fig, ax1 = plt.subplots(figsize=(9, 4.3))
    ax1.bar(yrs, refs, color="#cbd5e1", width=0.6, label="Total Referrals")
    ax1.set_xlabel("Referral Year")
    ax1.set_ylabel("Total Referrals", color="#334155")
    ax1.tick_params(axis="y", labelcolor="#334155")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(yrs, proc_r, marker="o", linewidth=2.3, color="#0d9488", label="Procured Rate (%)")
    ax2.plot(yrs, mo_r, marker="s", linewidth=2.3, color="#7c3aed", label="Multi-Organ Rate (%)")
    ax2.set_ylabel("Outcome Rate (%)", color="#0f172a")
    ax2.set_ylim(0, max(proc_r) * 1.35)
    ax1.set_title("Annual Referral Volume & Donation Rates (2015–2021)", fontsize=12.5, fontweight="bold", pad=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, edgecolor="#e2e8f0")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    p = EDA_PLOTS_DIR / "yearly_trends.png"
    _save_fig(p)
    paths["yearly_trends"] = "plots/eda/yearly_trends.png"

    # 5. Informative missingness audit
    ma = eda["missing_audit"][::-1]
    cols = [m["column"] for m in ma]
    m_no = [m["missing_non_procured_pct"] for m in ma]
    m_yes = [m["missing_procured_pct"] for m in ma]
    y_pos = np.arange(len(cols))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(y_pos + h / 2, m_no, height=h, color="#ef4444", alpha=0.85, label="Non-Procured (procured=False)")
    ax.barh(y_pos - h / 2, m_yes, height=h, color="#0d9488", alpha=0.9, label="Procured (procured=True)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cols, fontsize=9.2)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Informative Missingness Audit (Why ABO/Rh Are Excluded in Referral Mode)", fontsize=11.8, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, edgecolor="#e2e8f0")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    p = EDA_PLOTS_DIR / "missingness_audit.png"
    _save_fig(p)
    paths["missingness_audit"] = "plots/eda/missingness_audit.png"

    return paths


def _plot_experiment_charts(
    task_key: str,
    mode_key: str,
    plot_dir: Path,
    results_list: list[dict],
    roc_data: dict,
    pr_data: dict,
    cm_data: dict,
    shap_values: np.ndarray,
    X_shap_eval: np.ndarray,
    pretty_names: list[str],
    shap_model_name: str,
    shap_space: str,
) -> dict[str, str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    rel_prefix = f"plots/{task_key}/{mode_key}"
    title_prefix = f"{TASKS[task_key]['short_title']} — {MODES[mode_key]['short_title']}"
    paths = {}

    # 1. Combined ROC curve
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name in MODEL_NAMES:
        fpr, tpr, auc_val = roc_data[name]
        ax.plot(fpr, tpr, lw=2.2, color=PALETTE[name], label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.2, label="Random (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves: {title_prefix}", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, edgecolor="#e2e8f0")
    ax.grid(linestyle="--", alpha=0.35)
    _save_fig(plot_dir / "roc_curves.png")
    paths["roc"] = f"{rel_prefix}/roc_curves.png"

    # 2. Combined PR curve
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name in MODEL_NAMES:
        rec, prec, ap_val = pr_data[name]
        ax.plot(rec, prec, lw=2.2, color=PALETTE[name], label=f"{name} (AP = {ap_val:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves: {title_prefix}", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True, edgecolor="#e2e8f0")
    ax.grid(linestyle="--", alpha=0.35)
    _save_fig(plot_dir / "pr_curves.png")
    paths["pr"] = f"{rel_prefix}/pr_curves.png"

    # 3. Model metric comparison bar chart
    metric_keys = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1 (Opt)", "Precision (Opt)", "Recall (Opt)", "Accuracy (Opt)"]
    x = np.arange(len(metric_keys))
    width = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, r in enumerate(results_list):
        name = r["model"]
        vals = [
            r["roc_auc"],
            r["pr_auc"],
            r["optimal"]["f1"],
            r["optimal"]["precision"],
            r["optimal"]["recall"],
            r["optimal"]["accuracy"],
        ]
        ax.bar(x + (i - 1.5) * width, vals, width=width, color=PALETTE[name], label=MODEL_LABELS[name])
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison: {title_prefix}", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _save_fig(plot_dir / "model_comparison.png")
    paths["comparison"] = f"{rel_prefix}/model_comparison.png"

    # 4. 2x2 Confusion Matrices (at F1-optimal validation threshold)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.0))
    for ax, name in zip(axes.ravel(), MODEL_NAMES):
        cm, thr = cm_data[name]
        ax.imshow(cm, cmap="PuBuGn")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["Actual 0", "Actual 1"])
        vmax = max(cm.max(), 1)
        for ii in range(2):
            for jj in range(2):
                val = cm[ii, jj]
                ax.text(
                    jj,
                    ii,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if val > vmax * 0.55 else "#0f172a",
                )
        ax.set_title(f"{name}  (threshold = {thr:.3f})", fontsize=10.5, fontweight="bold")
    fig.suptitle(f"Confusion Matrices (Test Set): {title_prefix}", fontsize=12.5, fontweight="bold", y=1.01)
    _save_fig(plot_dir / "confusion_matrices.png")
    paths["confusion_matrices"] = f"{rel_prefix}/confusion_matrices.png"

    # 5. Global SHAP mean |SHAP| bar plot (top 15)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh([pretty_names[i] for i in top_idx], mean_abs[top_idx], color="#0d9488", height=0.68)
    for y_i, idx in enumerate(top_idx):
        ax.text(
            mean_abs[idx] + mean_abs[top_idx[-1]] * 0.015,
            y_i,
            f"{mean_abs[idx]:.3f}",
            va="center",
            fontsize=8.5,
            color="#0f172a",
        )
    ax.set_xlim(0, mean_abs[top_idx[-1]] * 1.18)
    ax.set_xlabel(f"Mean |SHAP value| ({shap_space} impact)")
    ax.set_title(f"Top 15 Global Features ({shap_model_name} SHAP): {title_prefix}", fontsize=11.3, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    _save_fig(plot_dir / "shap_bar.png")
    paths["shap_bar"] = f"{rel_prefix}/shap_bar.png"

    # 6. Global SHAP beeswarm summary plot
    fig = plt.figure(figsize=(8.8, 5.8))
    shap.summary_plot(
        shap_values,
        X_shap_eval,
        feature_names=pretty_names,
        max_display=15,
        show=False,
        plot_size=None,
    )
    plt.title(f"SHAP Summary Beeswarm ({shap_model_name}): {title_prefix}", fontsize=11.3, fontweight="bold", pad=12)
    _save_fig(plot_dir / "shap_summary.png")
    paths["shap_summary"] = f"{rel_prefix}/shap_summary.png"

    return paths


def _extract_sample_cases(clean_df: pd.DataFrame, X_test: pd.DataFrame, y_prob_best: np.ndarray, mode: str) -> list[dict]:
    """Select 3 anonymous realistic test-set profiles (high, moderate, low predicted likelihood)."""
    num_cols, bin_cols, cat_cols = get_feature_spec(mode)
    feature_cols = num_cols + bin_cols + cat_cols
    order = np.argsort(y_prob_best)

    high_idx = int(order[int(len(order) * 0.985)])
    mid_candidates = np.where((y_prob_best >= 0.35) & (y_prob_best <= 0.65))[0]
    mid_idx = int(mid_candidates[len(mid_candidates) // 2]) if len(mid_candidates) > 0 else int(order[len(order) // 2])
    low_idx = int(order[int(len(order) * 0.25)])

    picks = [
        ("high", "High-Likelihood Profile (Test Set Sample)", high_idx),
        ("moderate", "Borderline Profile (Test Set Sample)", mid_idx),
        ("low", "Low-Likelihood Profile (Test Set Sample)", low_idx),
    ]
    samples = []
    for key, label, pos in picks:
        row = X_test.iloc[pos]
        values = {}
        for c in feature_cols:
            v = row[c]
            if pd.isna(v):
                values[c] = ""
            elif c in bin_cols:
                values[c] = int(v)
            elif c in num_cols:
                values[c] = round(float(v), 2)
            else:
                values[c] = str(v)
        samples.append(
            {
                "key": key,
                "label": label,
                "approx_prob": round(float(y_prob_best[pos]), 3),
                "values": values,
            }
        )
    return samples


def train_all() -> dict:
    """Run complete EDA + training + SHAP + plotting pipeline."""
    t_start = time.time()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading ORCHID dataset from {DATA_PATH} ...")
    raw_df = load_raw_orchid(DATA_PATH)
    clean_df = engineer_features_and_targets(raw_df)
    print(f"      Loaded {len(raw_df):,} rows x {raw_df.shape[1]} columns.")

    print("[2/4] Computing EDA summary & generating EDA charts ...")
    eda = compute_eda_summary(raw_df, clean_df)
    eda_plots = _plot_eda(eda)
    eda["plots"] = eda_plots
    (ARTIFACTS_DIR / "eda_summary.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")

    print("[3/4] Training LR, RF, XGB, ANN across 2 tasks x 2 feature modes ...")
    experiments = {}
    sample_cases = {}

    for task_key, task_cfg in TASKS.items():
        experiments[task_key] = {}
        target_col = task_cfg["target_col"]

        for mode_key, mode_cfg in MODES.items():
            exp_t0 = time.time()
            print(f"\n  >>> Task: {task_key} | Mode: {mode_key}")

            X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
                clean_df, target_col, mode_key
            )
            num_cols, bin_cols, cat_cols = get_feature_spec(mode_key)
            print(
                f"      Split sizes: train={len(X_train):,}, val={len(X_val):,}, test={len(X_test):,} "
                f"| pos_rate={y_train.mean():.4f}"
            )

            # Fit preprocessor strictly on training split
            preprocessor = build_preprocessor(mode_key)
            X_train_t = preprocessor.fit_transform(X_train)
            X_val_t = preprocessor.transform(X_val)
            X_test_t = preprocessor.transform(X_test)

            raw_feat_names = list(preprocessor.get_feature_names_out())
            pretty_names = [prettify_encoded_feature(f) for f in raw_feat_names]

            exp_model_dir = MODELS_DIR / task_key / mode_key
            exp_model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(preprocessor, exp_model_dir / "preprocessor.pkl")

            # Compact background matrix for SHAP Linear/Kernel explainers
            rng = np.random.default_rng(RANDOM_STATE)
            bg_idx = rng.choice(len(X_train_t), size=min(100, len(X_train_t)), replace=False)
            X_bg = X_train_t[bg_idx].astype(np.float64)
            np.save(exp_model_dir / "shap_background.npy", X_bg)

            (exp_model_dir / "feature_names.json").write_text(
                json.dumps(
                    {
                        "encoded": raw_feat_names,
                        "pretty": pretty_names,
                        "numeric": num_cols,
                        "binary": bin_cols,
                        "categorical": cat_cols,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            models = _create_models()
            results_list = []
            roc_data = {}
            pr_data = {}
            cm_data = {}
            test_probs = {}
            trained_models = {}

            for name in MODEL_NAMES:
                m_t0 = time.time()
                model = models[name]
                model.fit(X_train_t, y_train)
                joblib.dump(model, exp_model_dir / f"{name}.pkl")
                trained_models[name] = model

                y_val_prob = model.predict_proba(X_val_t)[:, 1]
                y_test_prob = model.predict_proba(X_test_t)[:, 1]
                test_probs[name] = y_test_prob

                opt_thr = _find_optimal_f1_threshold(y_val, y_val_prob)
                roc_auc = float(roc_auc_score(y_test, y_test_prob))
                pr_auc = float(average_precision_score(y_test, y_test_prob))
                brier = float(brier_score_loss(y_test, y_test_prob))

                eval_default = _evaluate_at_threshold(y_test, y_test_prob, 0.50)
                eval_opt = _evaluate_at_threshold(y_test, y_test_prob, opt_thr)

                fpr, tpr, _ = roc_curve(y_test, y_test_prob)
                prec_c, rec_c, _ = precision_recall_curve(y_test, y_test_prob)
                roc_data[name] = (fpr, tpr, roc_auc)
                pr_data[name] = (rec_c, prec_c, pr_auc)
                cm_data[name] = (
                    np.array(
                        [
                            [eval_opt["tn"], eval_opt["fp"]],
                            [eval_opt["fn"], eval_opt["tp"]],
                        ]
                    ),
                    opt_thr,
                )

                train_sec = round(time.time() - m_t0, 2)
                print(
                    f"      [{name:3s}] AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  "
                    f"F1@opt={eval_opt['f1']:.4f} (thr={opt_thr:.3f})  Brier={brier:.4f}  ({train_sec}s)"
                )

                results_list.append(
                    {
                        "model": name,
                        "label": MODEL_LABELS[name],
                        "roc_auc": round(roc_auc, 4),
                        "pr_auc": round(pr_auc, 4),
                        "brier": round(brier, 4),
                        "optimal_threshold": round(opt_thr, 4),
                        "default": eval_default,
                        "optimal": eval_opt,
                        "train_seconds": train_sec,
                    }
                )

            # Pick best model by ROC-AUC (tie-break by PR-AUC)
            best_row = max(results_list, key=lambda r: (r["roc_auc"], r["pr_auc"]))
            best_name = best_row["model"]
            print(f"      -> Best model: {best_name} (ROC-AUC={best_row['roc_auc']:.4f})")

            # Global SHAP computation
            shap_eval_size = min(1000, len(X_test_t))
            eval_idx = rng.choice(len(X_test_t), size=shap_eval_size, replace=False)
            X_shap_eval = X_test_t[eval_idx].astype(np.float64)

            global_shap_rankings = {}
            # Primary plot uses XGB (exact, fast TreeSHAP) — or best tree model
            primary_shap_model = "XGB" if best_name in ("XGB", "ANN") else best_name
            primary_sv = None
            primary_space = "log-odds"

            for sname in ["XGB", "RF", "LR"]:
                try:
                    sub_n = 300 if sname == "RF" else shap_eval_size
                    sub_X = X_shap_eval[:sub_n]
                    sv, ev, space = compute_shap_matrix(sname, trained_models[sname], sub_X, X_bg)
                    mean_abs = np.mean(np.abs(sv), axis=0)
                    top_order = np.argsort(mean_abs)[::-1][:15]
                    global_shap_rankings[sname] = {
                        "space": space,
                        "base_value": round(float(ev), 5),
                        "sample_size": int(sub_n),
                        "top_features": [
                            {
                                "encoded": raw_feat_names[i],
                                "feature": pretty_names[i],
                                "mean_abs_shap": round(float(mean_abs[i]), 5),
                            }
                            for i in top_order
                        ],
                    }
                    if sname == primary_shap_model:
                        primary_sv = sv
                        primary_X = sub_X
                        primary_space = space
                except Exception as exc:
                    print(f"      [WARN] Global SHAP skipped for {sname}: {exc}")

            # Compact SHAP for ANN (50 samples)
            try:
                sub_X_ann = X_shap_eval[:50]
                sv_ann, ev_ann, space_ann = compute_shap_matrix("ANN", trained_models["ANN"], sub_X_ann, X_bg)
                mean_abs_ann = np.mean(np.abs(sv_ann), axis=0)
                top_order_ann = np.argsort(mean_abs_ann)[::-1][:15]
                global_shap_rankings["ANN"] = {
                    "space": space_ann,
                    "base_value": round(float(ev_ann), 5),
                    "sample_size": int(len(sub_X_ann)),
                    "top_features": [
                        {
                            "encoded": raw_feat_names[i],
                            "feature": pretty_names[i],
                            "mean_abs_shap": round(float(mean_abs_ann[i]), 5),
                        }
                        for i in top_order_ann
                    ],
                }
            except Exception as exc:
                print(f"      [WARN] Global SHAP skipped for ANN: {exc}")

            # Save plots
            plot_dir = PLOTS_DIR / task_key / mode_key
            plot_paths = _plot_experiment_charts(
                task_key=task_key,
                mode_key=mode_key,
                plot_dir=plot_dir,
                results_list=results_list,
                roc_data=roc_data,
                pr_data=pr_data,
                cm_data=cm_data,
                shap_values=primary_sv,
                X_shap_eval=primary_X,
                pretty_names=pretty_names,
                shap_model_name=primary_shap_model,
                shap_space=primary_space,
            )

            # Save anonymous sample cases once per mode (from donor_selection)
            if task_key == "donor_selection":
                sample_cases[mode_key] = _extract_sample_cases(
                    clean_df, X_test, test_probs[best_name], mode_key
                )

            excluded = list(ALWAYS_EXCLUDED)
            if mode_key == "referral":
                excluded.extend(REFERRAL_ADDITIONAL_EXCLUDED)

            experiments[task_key][mode_key] = {
                "task": task_key,
                "mode": mode_key,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_test": int(len(X_test)),
                "n_features_raw": int(len(num_cols) + len(bin_cols) + len(cat_cols)),
                "n_features_encoded": int(len(raw_feat_names)),
                "positive_rate_train": round(float(y_train.mean()), 4),
                "positive_rate_test": round(float(y_test.mean()), 4),
                "best_model": best_name,
                "best_roc_auc": best_row["roc_auc"],
                "best_pr_auc": best_row["pr_auc"],
                "results": results_list,
                "primary_shap_model": primary_shap_model,
                "primary_shap_space": primary_space,
                "global_shap": global_shap_rankings,
                "plots": plot_paths,
                "features_included": {
                    "numeric": num_cols,
                    "binary": bin_cols,
                    "categorical": cat_cols,
                },
                "features_excluded": [
                    {"feature": f, "reason": r} for f, r in excluded
                ],
                "elapsed_seconds": round(time.time() - exp_t0, 2),
            }

    print("\n[4/4] Saving metadata.json and sample_cases.json ...")
    metadata = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_training_seconds": round(time.time() - t_start, 2),
        "dataset_path": str(DATA_PATH.name),
        "total_rows": eda["total_rows"],
        "total_columns": eda["total_columns"],
        "tasks": TASKS,
        "modes": MODES,
        "models": MODEL_LABELS,
        "experiments": experiments,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "sample_cases.json").write_text(json.dumps(sample_cases, indent=2), encoding="utf-8")
    print(f"Done in {metadata['total_training_seconds']:.1f}s! Artifacts saved to {ARTIFACTS_DIR}")
    return metadata


if __name__ == "__main__":
    train_all()
