"""ORCHID dataset loading, cleaning, feature engineering, splitting, and preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    ABO_LIST,
    CIRCUMSTANCE_KEEP,
    CIRCUMSTANCE_SYNONYMS,
    COD_UNOS_KEEP,
    COD_UNOS_SYNONYMS,
    DATA_PATH,
    DAYS_ORDER,
    GENDER_LIST,
    MOD_KEEP,
    MOD_SYNONYMS,
    OPO_LIST,
    ORGAN_DISPLAY_NAMES,
    OUTCOME_COLS,
    RACE_LIST,
    RANDOM_STATE,
    RH_LIST,
    get_feature_spec,
)


def _normalize_category(series: pd.Series, synonyms: dict[str, str], keep: list[str]) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace(synonyms)
    cleaned = cleaned.fillna("Unknown")
    cleaned = cleaned.where(cleaned.isin(keep + ["Unknown"]), other="Other")
    return cleaned.astype(str)


def _bool_to_int(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
    )
    return mapped.fillna(0).astype(int)


def load_raw_orchid(path=DATA_PATH) -> pd.DataFrame:
    """Load the raw ORCHID referrals CSV."""
    return pd.read_csv(path, low_memory=False)


def engineer_features_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw ORCHID referrals and engineer leak-free referral & workflow columns plus targets."""
    out = df.copy()

    # Targets
    out["target_donor_selection"] = _bool_to_int(out["procured"])
    tx_count = sum((out[c] == "Transplanted").astype(int) for c in OUTCOME_COLS)
    out["transplanted_organ_count"] = tx_count
    out["target_multi_organ"] = (tx_count >= 2).astype(int)

    # Numeric sanitization (physiologically plausible ranges)
    age = pd.to_numeric(out["Age"], errors="coerce")
    out["Age"] = age.where((age >= 0) & (age <= 110), np.nan)

    height = pd.to_numeric(out["HeightIn"], errors="coerce")
    out["HeightIn"] = height.where((height >= 12) & (height <= 96), np.nan)

    weight = pd.to_numeric(out["WeightKg"], errors="coerce")
    out["WeightKg"] = weight.where((weight >= 0.5) & (weight <= 400), np.nan)

    height_m = out["HeightIn"] * 0.0254
    bmi = out["WeightKg"] / np.where(height_m > 0, height_m**2, np.nan)
    out["BMI"] = pd.Series(bmi, index=out.index).where((bmi >= 8) & (bmi <= 85), np.nan)

    out["Referral_Year"] = pd.to_numeric(out["Referral_Year"], errors="coerce")

    # Timestamps
    t_ref = pd.to_datetime(out["time_referred"], errors="coerce")
    out["Referral_Month"] = t_ref.dt.month
    out["Referral_Hour"] = t_ref.dt.hour

    t_app = pd.to_datetime(out["time_approached"], errors="coerce")
    t_auth = pd.to_datetime(out["time_authorized"], errors="coerce")

    ref_to_app = (t_app - t_ref).dt.total_seconds() / 3600.0
    out["ref_to_approach_hours"] = ref_to_app.where((ref_to_app >= 0) & (ref_to_app <= 720), np.nan)

    app_to_auth = (t_auth - t_app).dt.total_seconds() / 3600.0
    out["approach_to_auth_hours"] = app_to_auth.where((app_to_auth >= 0) & (app_to_auth <= 720), np.nan)

    # Booleans
    for bcol in ["brain_death", "Tissue_Referral", "Eye_Referral", "approached", "authorized"]:
        out[bcol] = _bool_to_int(out[bcol])

    # Categoricals
    out["Gender"] = (
        out["Gender"].astype("string").str.strip().fillna("Unknown").where(
            out["Gender"].astype("string").str.strip().isin(GENDER_LIST), "Unknown"
        ).astype(str)
    )
    out["Race"] = (
        out["Race"].astype("string").str.strip().fillna("Other / Unknown").where(
            out["Race"].astype("string").str.strip().isin(RACE_LIST), "Other / Unknown"
        ).astype(str)
    )
    out["OPO"] = (
        out["OPO"].astype("string").str.strip().fillna("OPO1").where(
            out["OPO"].astype("string").str.strip().isin(OPO_LIST), "OPO1"
        ).astype(str)
    )
    out["Referral_DayofWeek"] = (
        out["Referral_DayofWeek"].astype("string").str.strip().fillna("Monday").where(
            out["Referral_DayofWeek"].astype("string").str.strip().isin(DAYS_ORDER), "Monday"
        ).astype(str)
    )

    out["Cause_of_Death_UNOS"] = _normalize_category(
        out["Cause_of_Death_UNOS"], COD_UNOS_SYNONYMS, COD_UNOS_KEEP
    )
    out["Mechanism_of_Death"] = _normalize_category(
        out["Mechanism_of_Death"], MOD_SYNONYMS, MOD_KEEP
    )
    out["Circumstances_of_Death"] = _normalize_category(
        out["Circumstances_of_Death"], CIRCUMSTANCE_SYNONYMS, CIRCUMSTANCE_KEEP
    )

    abo = out["ABO_BloodType"].astype("string").str.strip().fillna("Unknown")
    out["ABO_BloodType"] = abo.where(abo.isin(ABO_LIST), "Unknown").astype(str)

    rh = out["ABO_Rh"].astype("string").str.strip().fillna("Unknown")
    out["ABO_Rh"] = rh.where(rh.isin(RH_LIST), "Unknown").astype(str)

    return out


def build_single_row_dataframe(payload: dict, mode: str) -> pd.DataFrame:
    """Convert a validated web-form input dictionary into a single-row DataFrame matching mode."""
    num_cols, bin_cols, cat_cols = get_feature_spec(mode)
    row = {}

    for col in num_cols:
        val = payload.get(col)
        if val is None or str(val).strip() == "":
            row[col] = np.nan
        else:
            row[col] = float(val)

    # Auto-compute BMI from HeightIn & WeightKg when omitted
    if "BMI" in num_cols and (np.isnan(row["BMI"]) or row["BMI"] <= 0):
        h = row.get("HeightIn", np.nan)
        w = row.get("WeightKg", np.nan)
        if not np.isnan(h) and not np.isnan(w) and h > 0:
            bmi = w / ((h * 0.0254) ** 2)
            row["BMI"] = round(float(np.clip(bmi, 8.0, 85.0)), 2)

    for col in bin_cols:
        val = payload.get(col, 0)
        if isinstance(val, bool):
            row[col] = int(val)
        else:
            row[col] = 1 if str(val).strip().lower() in ("1", "true", "yes", "on") else 0

    for col in cat_cols:
        val = payload.get(col, "Unknown")
        row[col] = str(val).strip() if val is not None and str(val).strip() != "" else "Unknown"

    return pd.DataFrame([row], columns=num_cols + bin_cols + cat_cols)


def build_preprocessor(mode: str) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer for the given feature mode."""
    num_cols, bin_cols, cat_cols = get_feature_spec(mode)

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("bin", binary_pipe, bin_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def stratified_split(df: pd.DataFrame, target_col: str, mode: str):
    """Create a leakage-free 70 / 10 / 20 stratified train / val / test split."""
    num_cols, bin_cols, cat_cols = get_feature_spec(mode)
    feature_cols = num_cols + bin_cols + cat_cols
    X = df[feature_cols].copy()
    y = df[target_col].astype(int).to_numpy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    # 0.125 of 0.80 == 0.10 of total
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.125, stratify=y_train_val, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_eda_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Compute structured EDA statistics for the web dashboard & reports."""
    n_rows = int(len(raw_df))
    procured_n = int(clean_df["target_donor_selection"].sum())
    transplanted_n = int(_bool_to_int(raw_df["transplanted"]).sum())
    multi_organ_n = int(clean_df["target_multi_organ"].sum())
    approached_n = int(clean_df["approached"].sum())
    authorized_n = int(clean_df["authorized"].sum())

    # Organ outcome counts (shows exact availability for all 8 organs)
    organ_stats = []
    for col in OUTCOME_COLS:
        vc = raw_df[col].value_counts(dropna=True).to_dict()
        tx = int(vc.get("Transplanted", 0))
        res = int(vc.get("Recovered for Research", 0))
        nottx = int(vc.get("Recovered for Transplant but not Transplanted", 0))
        non_null = tx + res + nottx
        organ_stats.append(
            {
                "column": col,
                "organ": ORGAN_DISPLAY_NAMES[col],
                "transplanted": tx,
                "research": res,
                "recovered_not_tx": nottx,
                "total_recorded": non_null,
                "missing_pct": round((1 - non_null / n_rows) * 100, 2),
                "tx_rate_all_pct": round(tx / n_rows * 100, 2),
            }
        )

    # Organ count distribution (0..8)
    count_dist = clean_df["transplanted_organ_count"].value_counts().sort_index().to_dict()
    organ_count_dist = [{"organs": int(k), "count": int(v)} for k, v in count_dist.items()]

    # Yearly breakdown
    yearly = []
    for yr, grp in clean_df.groupby("Referral_Year"):
        yearly.append(
            {
                "year": int(yr),
                "referrals": int(len(grp)),
                "approached": int(grp["approached"].sum()),
                "authorized": int(grp["authorized"].sum()),
                "procured": int(grp["target_donor_selection"].sum()),
                "multi_organ": int(grp["target_multi_organ"].sum()),
                "procured_rate_pct": round(float(grp["target_donor_selection"].mean() * 100), 2),
                "multi_organ_rate_pct": round(float(grp["target_multi_organ"].mean() * 100), 2),
            }
        )

    # OPO breakdown
    opo_stats = []
    for opo, grp in clean_df.groupby("OPO"):
        opo_stats.append(
            {
                "opo": str(opo),
                "referrals": int(len(grp)),
                "procured": int(grp["target_donor_selection"].sum()),
                "multi_organ": int(grp["target_multi_organ"].sum()),
                "procured_rate_pct": round(float(grp["target_donor_selection"].mean() * 100), 2),
            }
        )
    opo_stats.sort(key=lambda x: x["opo"])

    # Informative missingness audit (proves why ABO_BloodType / ABO_Rh excluded in referral mode)
    audit_cols = [
        "Age",
        "HeightIn",
        "WeightKg",
        "Cause_of_Death_UNOS",
        "Mechanism_of_Death",
        "Circumstances_of_Death",
        "Cause_of_Death_OPO",
        "ABO_BloodType",
        "ABO_Rh",
        "time_asystole",
        "time_brain_death",
    ]
    missing_audit = []
    proc_mask = clean_df["target_donor_selection"] == 1
    for col in audit_cols:
        miss_all = round(float(raw_df[col].isna().mean() * 100), 1)
        miss_no = round(float(raw_df.loc[~proc_mask, col].isna().mean() * 100), 1)
        miss_yes = round(float(raw_df.loc[proc_mask, col].isna().mean() * 100), 1)
        missing_audit.append(
            {
                "column": col,
                "missing_all_pct": miss_all,
                "missing_non_procured_pct": miss_no,
                "missing_procured_pct": miss_yes,
                "gap_pct": round(miss_no - miss_yes, 1),
            }
        )

    # Workflow funnel check
    auth_proc_crosstab = {
        "auth_false_proc_false": int(((clean_df["authorized"] == 0) & (clean_df["target_donor_selection"] == 0)).sum()),
        "auth_false_proc_true": int(((clean_df["authorized"] == 0) & (clean_df["target_donor_selection"] == 1)).sum()),
        "auth_true_proc_false": int(((clean_df["authorized"] == 1) & (clean_df["target_donor_selection"] == 0)).sum()),
        "auth_true_proc_true": int(((clean_df["authorized"] == 1) & (clean_df["target_donor_selection"] == 1)).sum()),
    }

    # Numeric summary
    num_summary = {}
    for col in ["Age", "HeightIn", "WeightKg", "BMI"]:
        s = clean_df[col].dropna()
        num_summary[col] = {
            "min": round(float(s.min()), 1),
            "median": round(float(s.median()), 1),
            "mean": round(float(s.mean()), 1),
            "max": round(float(s.max()), 1),
            "missing_pct": round(float(clean_df[col].isna().mean() * 100), 2),
        }

    return {
        "dataset_name": "ORCHID Referrals (media/referrals.csv)",
        "total_rows": n_rows,
        "total_columns": int(len(raw_df.columns)),
        "total_oposs": int(raw_df["OPO"].nunique()),
        "total_hospitals": int(raw_df["HospitalID"].nunique()),
        "year_range": f"{int(clean_df['Referral_Year'].min())}–{int(clean_df['Referral_Year'].max())}",
        "funnel": {
            "referrals": n_rows,
            "approached": approached_n,
            "approached_pct": round(approached_n / n_rows * 100, 2),
            "authorized": authorized_n,
            "authorized_pct": round(authorized_n / n_rows * 100, 2),
            "procured": procured_n,
            "procured_pct": round(procured_n / n_rows * 100, 2),
            "transplanted": transplanted_n,
            "transplanted_pct": round(transplanted_n / n_rows * 100, 2),
            "multi_organ": multi_organ_n,
            "multi_organ_pct": round(multi_organ_n / n_rows * 100, 2),
            "multi_organ_among_transplanted_pct": round(multi_organ_n / max(transplanted_n, 1) * 100, 2),
        },
        "auth_proc_crosstab": auth_proc_crosstab,
        "organ_stats": organ_stats,
        "organ_count_dist": organ_count_dist,
        "yearly": yearly,
        "opo_stats": opo_stats,
        "missing_audit": missing_audit,
        "numeric_summary": num_summary,
        "raw_columns": list(raw_df.columns),
        "dropdown_options": {
            "Gender": GENDER_LIST,
            "Race": RACE_LIST,
            "OPO": OPO_LIST,
            "Cause_of_Death_UNOS": COD_UNOS_KEEP + ["Unknown"],
            "Mechanism_of_Death": MOD_KEEP + ["Unknown"],
            "Circumstances_of_Death": CIRCUMSTANCE_KEEP + ["Unknown"],
            "Referral_DayofWeek": DAYS_ORDER,
            "ABO_BloodType": ABO_LIST,
            "ABO_Rh": RH_LIST,
        },
    }
