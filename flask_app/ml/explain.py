"""Per-prediction inference, 4-model consensus, and local SHAP explanation."""
from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    MODEL_LABELS,
    MODEL_NAMES,
    MODELS_DIR,
    RAW_FEATURE_DISPLAY_NAMES,
    TASKS,
)
from .data_prep import build_single_row_dataframe
from .train import compute_shap_matrix


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_eda_summary() -> dict:
    return json.loads((ARTIFACTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_sample_cases() -> dict:
    return json.loads((ARTIFACTS_DIR / "sample_cases.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def load_bundle(task_key: str, mode_key: str) -> dict:
    """Cache preprocessor, models, feature names, and SHAP background for a (task, mode) pair."""
    exp_dir = MODELS_DIR / task_key / mode_key
    preprocessor = joblib.load(exp_dir / "preprocessor.pkl")
    feature_info = json.loads((exp_dir / "feature_names.json").read_text(encoding="utf-8"))
    shap_bg = np.load(exp_dir / "shap_background.npy")
    models = {name: joblib.load(exp_dir / f"{name}.pkl") for name in MODEL_NAMES}
    return {
        "preprocessor": preprocessor,
        "feature_info": feature_info,
        "shap_bg": shap_bg,
        "models": models,
    }


def clear_caches() -> None:
    load_metadata.cache_clear()
    load_eda_summary.cache_clear()
    load_sample_cases.cache_clear()
    load_bundle.cache_clear()


def _risk_tier(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.50):
        return "High"
    if prob >= max(threshold * 0.6, 0.15):
        return "Moderate"
    return "Low"


def _humanize_raw_input(row_df: pd.DataFrame) -> list[dict]:
    items = []
    for col in row_df.columns:
        val = row_df.iloc[0][col]
        if pd.isna(val):
            display_val = "Not provided (median-imputed)"
        elif col in ("brain_death", "Tissue_Referral", "Eye_Referral", "approached", "authorized"):
            display_val = "Yes" if int(val) == 1 else "No"
        elif isinstance(val, (float, np.floating)):
            display_val = f"{float(val):.2f}".rstrip("0").rstrip(".")
        else:
            display_val = str(val)
        items.append(
            {
                "key": col,
                "label": RAW_FEATURE_DISPLAY_NAMES.get(col, col),
                "value": display_val,
            }
        )
    return items


def render_local_shap_chart(
    contributors: list[dict],
    title: str,
    space: str,
    base_value: float,
    prob: float,
) -> str:
    """Render a crisp diverging horizontal bar chart of local SHAP values as base64 PNG."""
    top = contributors[:12][::-1]
    labels = [c["feature"] for c in top]
    vals = [c["shap_value"] for c in top]
    colors = ["#0d9488" if v >= 0 else "#dc2626" for v in vals]

    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.36 * len(top) + 1.4)))
    fig.patch.set_facecolor("white")
    bars = ax.barh(labels, vals, color=colors, height=0.64)
    ax.axvline(0, color="#334155", linewidth=1.0)

    max_abs = max((abs(v) for v in vals), default=0.05)
    pad = max_abs * 0.03
    for bar, v in zip(bars, vals):
        ha = "left" if v >= 0 else "right"
        offset = pad if v >= 0 else -pad
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.3,
            color="#0f172a",
            fontweight="bold",
        )

    ax.set_xlim(-(max_abs * 1.28), max_abs * 1.28)
    ax.set_xlabel(f"SHAP Contribution ({space}) — Teal increases likelihood, Red decreases likelihood")
    ax.set_title(
        f"{title}  |  Predicted Probability: {prob*100:.1f}%  (Base {space}: {base_value:.3f})",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _explain_single_task(
    task_key: str,
    mode_key: str,
    selected_model: str,
    row_df: pd.DataFrame,
    meta: dict,
) -> dict[str, Any]:
    exp_meta = meta["experiments"][task_key][mode_key]
    bundle = load_bundle(task_key, mode_key)

    model_choice = exp_meta["best_model"] if selected_model == "BEST" else selected_model
    if model_choice not in MODEL_NAMES:
        model_choice = exp_meta["best_model"]

    X_t = bundle["preprocessor"].transform(row_df).astype(np.float64)
    pretty_names = bundle["feature_info"]["pretty"]
    encoded_names = bundle["feature_info"]["encoded"]

    # Consensus across all 4 models
    consensus = []
    metrics_by_model = {r["model"]: r for r in exp_meta["results"]}
    chosen_prob = None
    chosen_opt_thr = 0.5

    for name in MODEL_NAMES:
        m = bundle["models"][name]
        prob = float(m.predict_proba(X_t)[0, 1])
        m_meta = metrics_by_model[name]
        opt_thr = float(m_meta["optimal_threshold"])
        pred_opt = int(prob >= opt_thr)
        pred_default = int(prob >= 0.50)

        consensus.append(
            {
                "model": name,
                "label": MODEL_LABELS[name],
                "is_selected": name == model_choice,
                "is_best": name == exp_meta["best_model"],
                "probability": round(prob, 4),
                "probability_pct": round(prob * 100, 2),
                "optimal_threshold": round(opt_thr, 4),
                "predicted_class_opt": pred_opt,
                "predicted_label_opt": (
                    TASKS[task_key]["positive_label"] if pred_opt == 1 else TASKS[task_key]["negative_label"]
                ),
                "predicted_class_default": pred_default,
                "roc_auc": m_meta["roc_auc"],
            }
        )
        if name == model_choice:
            chosen_prob = prob
            chosen_opt_thr = opt_thr

    # Local SHAP for the chosen model
    sv, base_val, space = compute_shap_matrix(
        model_choice, bundle["models"][model_choice], X_t, bundle["shap_bg"]
    )
    vals = np.ravel(sv)
    order = np.argsort(np.abs(vals))[::-1]

    contributors = []
    for idx in order[:15]:
        v = float(vals[idx])
        contributors.append(
            {
                "encoded": encoded_names[idx],
                "feature": pretty_names[idx],
                "shap_value": round(v, 5),
                "abs_shap": round(abs(v), 5),
                "direction": "increases" if v >= 0 else "decreases",
                "encoded_value": round(float(X_t[0, idx]), 3),
            }
        )

    chart_b64 = render_local_shap_chart(
        contributors=contributors,
        title=f"{TASKS[task_key]['short_title']} ({model_choice} Local SHAP)",
        space=space,
        base_value=base_val,
        prob=chosen_prob,
    )

    pred_opt = int(chosen_prob >= chosen_opt_thr)
    return {
        "task_key": task_key,
        "task_title": TASKS[task_key]["title"],
        "selected_model": model_choice,
        "selected_model_label": MODEL_LABELS[model_choice],
        "probability": round(chosen_prob, 4),
        "probability_pct": round(chosen_prob * 100, 2),
        "base_rate_pct": round(exp_meta["positive_rate_test"] * 100, 2),
        "optimal_threshold": round(chosen_opt_thr, 4),
        "predicted_class_opt": pred_opt,
        "predicted_label_opt": (
            TASKS[task_key]["positive_label"] if pred_opt == 1 else TASKS[task_key]["negative_label"]
        ),
        "predicted_class_default": int(chosen_prob >= 0.50),
        "predicted_label_default": (
            TASKS[task_key]["positive_label"] if chosen_prob >= 0.50 else TASKS[task_key]["negative_label"]
        ),
        "risk_tier": _risk_tier(chosen_prob, chosen_opt_thr),
        "consensus": consensus,
        "shap_space": space,
        "shap_base_value": round(float(base_val), 5),
        "top_positive": [c for c in contributors if c["shap_value"] > 0][:5],
        "top_negative": [c for c in contributors if c["shap_value"] < 0][:5],
        "contributors": contributors,
        "shap_chart_b64": chart_b64,
    }


def predict_and_explain(payload: dict, mode_key: str, selected_model: str = "BEST") -> dict[str, Any]:
    """Run dual-task prediction (Donor Selection + Multi-Organ) with local SHAP & 4-model consensus."""
    meta = load_metadata()
    if mode_key not in meta["modes"]:
        raise ValueError(f"Invalid mode: {mode_key}")

    row_df = build_single_row_dataframe(payload, mode_key)
    donor_res = _explain_single_task("donor_selection", mode_key, selected_model, row_df, meta)
    multi_res = _explain_single_task("multi_organ", mode_key, selected_model, row_df, meta)

    return {
        "mode_key": mode_key,
        "mode_title": meta["modes"][mode_key]["title"],
        "mode_caveat": meta["modes"][mode_key]["caveat"],
        "requested_model": selected_model,
        "inputs": _humanize_raw_input(row_df),
        "raw_input_values": {c: (None if pd.isna(row_df.iloc[0][c]) else row_df.iloc[0][c].item() if hasattr(row_df.iloc[0][c], "item") else row_df.iloc[0][c]) for c in row_df.columns},
        "donor_selection": donor_res,
        "multi_organ": multi_res,
    }
