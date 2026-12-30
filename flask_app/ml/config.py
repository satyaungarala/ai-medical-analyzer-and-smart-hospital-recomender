"""Central configuration for paths, tasks, feature modes, and human-readable labels."""
from pathlib import Path

FLASK_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = FLASK_DIR.parent
DATA_PATH = PROJECT_ROOT / "media" / "referrals.csv"

ARTIFACTS_DIR = FLASK_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_PLOTS_DIR = PLOTS_DIR / "eda"
REPORTS_DB_PATH = ARTIFACTS_DIR / "predictions.db"

RANDOM_STATE = 42

OUTCOME_COLS = [
    "outcome_heart",
    "outcome_liver",
    "outcome_kidney_left",
    "outcome_kidney_right",
    "outcome_lung_left",
    "outcome_lung_right",
    "outcome_intestine",
    "outcome_pancreas",
]

ORGAN_DISPLAY_NAMES = {
    "outcome_heart": "Heart",
    "outcome_liver": "Liver",
    "outcome_kidney_left": "Left Kidney",
    "outcome_kidney_right": "Right Kidney",
    "outcome_lung_left": "Left Lung",
    "outcome_lung_right": "Right Lung",
    "outcome_intestine": "Intestine",
    "outcome_pancreas": "Pancreas",
}

TASKS = {
    "donor_selection": {
        "key": "donor_selection",
        "title": "Donor Selection",
        "short_title": "Donor Selection",
        "target_col": "target_donor_selection",
        "positive_label": "Selected (Procured Donor)",
        "negative_label": "Not Selected (Not Procured)",
        "description": (
            "Predicts whether a referred patient progresses to actual organ procurement "
            "(procured == True)."
        ),
    },
    "multi_organ": {
        "key": "multi_organ",
        "title": "Multi-Organ Transplantation",
        "short_title": "Multi-Organ (2+)",
        "target_col": "target_multi_organ",
        "positive_label": "Multi-Organ Transplant (2+ Organs)",
        "negative_label": "0 or 1 Organ Transplanted",
        "description": (
            "Predicts whether a referral results in at least 2 distinct organs transplanted "
            "across the 8 ORCHID outcome_* fields."
        ),
    },
}

MODES = {
    "referral": {
        "key": "referral",
        "title": "Referral Stage (Leakage-Free)",
        "short_title": "Referral (Leakage-Free)",
        "description": (
            "Uses only pre-procurement clinical, demographic, and referral-context features. "
            "Excludes post-referral workflow actions (approached, authorized), procurement fields "
            "(Procured_Year, time_procured), organ outcomes, and heavily downstream-missing blood "
            "typing (ABO_BloodType, ABO_Rh)."
        ),
        "caveat": (
            "Note: In ORCHID, brain_death and retrospective missingness in Cause/Mechanism/Height "
            "still reflect real-world clinical workup depth recorded in the registry."
        ),
    },
    "workflow": {
        "key": "workflow",
        "title": "Workflow Stage (Post-Approach / Auth)",
        "short_title": "Workflow (Post-Approach)",
        "description": (
            "Optional operational stage adding approach/authorization status, blood typing "
            "(ABO_BloodType, ABO_Rh), and pre-procurement timing intervals. Direct targets "
            "(procured, transplanted, Procured_Year, time_procured, outcome_*) remain strictly excluded."
        ),
        "caveat": (
            "Because no referral in ORCHID is procured without authorization (0 / 121,112), "
            "this mode reflects late-stage pre-procurement prediction and must not be confused "
            "with early referral screening."
        ),
    },
}

MODEL_NAMES = ["LR", "RF", "XGB", "ANN"]

MODEL_LABELS = {
    "LR": "Logistic Regression",
    "RF": "Random Forest",
    "XGB": "XGBoost",
    "ANN": "Artificial Neural Network (MLP)",
}

# Feature groups
REFERRAL_NUMERIC = [
    "Age",
    "HeightIn",
    "WeightKg",
    "BMI",
    "Referral_Year",
    "Referral_Month",
    "Referral_Hour",
]

REFERRAL_BINARY = [
    "brain_death",
    "Tissue_Referral",
    "Eye_Referral",
]

REFERRAL_CATEGORICAL = [
    "Gender",
    "Race",
    "OPO",
    "Cause_of_Death_UNOS",
    "Mechanism_of_Death",
    "Circumstances_of_Death",
    "Referral_DayofWeek",
]

WORKFLOW_EXTRA_NUMERIC = [
    "ref_to_approach_hours",
    "approach_to_auth_hours",
]

WORKFLOW_EXTRA_BINARY = [
    "approached",
    "authorized",
]

WORKFLOW_EXTRA_CATEGORICAL = [
    "ABO_BloodType",
    "ABO_Rh",
]

ALWAYS_EXCLUDED = [
    ("PatientID", "Unique identifier — excluded to prevent memorization."),
    ("HospitalID", "High-cardinality identifier (557 hospitals) — excluded to prevent overfitting."),
    ("Cause_of_Death_OPO", "75.7% missing with 80 free-text values; largely redundant with UNOS coding."),
    ("procured", "Direct target variable (Donor Selection)."),
    ("transplanted", "Post-procurement outcome variable (direct leakage)."),
    ("Procured_Year", "Populated only when procured (direct target leakage)."),
    ("time_procured", "Populated only when procured (direct target leakage)."),
    ("time_asystole", "Missingness diverges sharply between DCD and DBD pathways."),
    ("time_brain_death", "96.6% missing in non-procured vs 19.8% in procured (informative missingness)."),
    ("outcome_* (8 columns)", "Post-procurement organ outcomes used to derive Multi-Organ target."),
]

REFERRAL_ADDITIONAL_EXCLUDED = [
    ("approached", "Post-referral administrative action — included only in Workflow mode."),
    ("authorized", "Post-approach consent status (0/121,112 procured if False) — Workflow mode only."),
    ("time_approached", "Post-referral timestamp — used only as interval in Workflow mode."),
    ("time_authorized", "Post-approach timestamp — used only as interval in Workflow mode."),
    ("ABO_BloodType", "93.0% missing in non-procured vs 0.0% in procured (workup leakage) — Workflow mode only."),
    ("ABO_Rh", "97.0% missing in non-procured vs 47.1% in procured (workup leakage) — Workflow mode only."),
]

RAW_FEATURE_DISPLAY_NAMES = {
    "Age": "Age (years)",
    "HeightIn": "Height (in)",
    "WeightKg": "Weight (kg)",
    "BMI": "BMI (kg/m²)",
    "Referral_Year": "Referral Year",
    "Referral_Month": "Referral Month",
    "Referral_Hour": "Referral Hour (0-23)",
    "brain_death": "Brain Death (DBD)",
    "Tissue_Referral": "Tissue Referral",
    "Eye_Referral": "Eye Referral",
    "Gender": "Gender",
    "Race": "Race / Ethnicity",
    "OPO": "OPO Region",
    "Cause_of_Death_UNOS": "Cause of Death (UNOS)",
    "Mechanism_of_Death": "Mechanism of Death",
    "Circumstances_of_Death": "Circumstances of Death",
    "Referral_DayofWeek": "Referral Day of Week",
    "approached": "Approached for Donation",
    "authorized": "Authorization Granted",
    "ABO_BloodType": "ABO Blood Type",
    "ABO_Rh": "ABO Rh Factor",
    "ref_to_approach_hours": "Referral → Approach (hrs)",
    "approach_to_auth_hours": "Approach → Auth (hrs)",
}

# Canonical category synonym maps
COD_UNOS_SYNONYMS = {
    "Cerebrovascular / Stroke": "CVA/Stroke",
    "Other, specify": "Other",
    "Cardiac - Other, specify": "Cardiac - Other",
    "Respiratory - Other, specify": "Respiratory - Other",
    "ICB / ICH": "CVA/Stroke",
}

MOD_SYNONYMS = {
    "Intracranial Hemmorrhage / Stroke": "ICH/Stroke",
    "Death from Natural Causes": "Natural Causes",
    "Drug / Intoxication": "Drug Intoxication",
    "Gunshot Wound": "Gun Shot Wound",
}

CIRCUMSTANCE_SYNONYMS = {
    "Death from Natural Causes": "Natural Causes",
    "Motor Vehicle Accident": "MVA",
    "Non-Motor Vehicle Accident": "Accident, Non-MVA",
    "Alleged Suicide": "Suicide",
}

# Keep clean frequent categories; rare values mapped to "Other" (fitted/fixed domain list)
COD_UNOS_KEEP = [
    "Anoxia",
    "CVA/Stroke",
    "Head Trauma",
    "Infectious Disease - Viral",
    "Sepsis",
    "Cardiac - Other",
    "Respiratory - Other",
    "ESLD",
    "CNS Tumor",
    "Pneumonia",
    "Cancer",
    "Other",
]

MOD_KEEP = [
    "Cardiovascular",
    "Natural Causes",
    "ICH/Stroke",
    "None of the Above",
    "Blunt Injury",
    "Drug Intoxication",
    "Gun Shot Wound",
    "Asphyxiation",
    "Seizure",
    "Drowning",
    "Other",
]

CIRCUMSTANCE_KEEP = [
    "Natural Causes",
    "None of the Above",
    "Accident, Non-MVA",
    "MVA",
    "Suicide",
    "Homicide",
    "Other",
]

DAYS_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
OPO_LIST = ["OPO1", "OPO2", "OPO3", "OPO4", "OPO5", "OPO6"]
GENDER_LIST = ["M", "F", "Unknown"]
RACE_LIST = [
    "White / Caucasian",
    "Black / African American",
    "Hispanic",
    "Other / Unknown",
]
ABO_LIST = ["O", "A", "A1", "A2", "B", "AB", "A1B", "A2B", "Unknown"]
RH_LIST = ["Positive", "Negative", "Unknown"]


def get_feature_spec(mode: str):
    """Return numeric, binary, categorical feature lists for the requested mode."""
    if mode == "referral":
        return (
            list(REFERRAL_NUMERIC),
            list(REFERRAL_BINARY),
            list(REFERRAL_CATEGORICAL),
        )
    elif mode == "workflow":
        return (
            list(REFERRAL_NUMERIC) + list(WORKFLOW_EXTRA_NUMERIC),
            list(REFERRAL_BINARY) + list(WORKFLOW_EXTRA_BINARY),
            list(REFERRAL_CATEGORICAL) + list(WORKFLOW_EXTRA_CATEGORICAL),
        )
    raise ValueError(f"Unknown mode: {mode}")


def prettify_encoded_feature(encoded_name: str) -> str:
    """Convert ColumnTransformer feature name to a clean human-readable label."""
    if "__" in encoded_name:
        prefix, rest = encoded_name.split("__", 1)
    else:
        prefix, rest = "", encoded_name

    if prefix in ("num", "bin"):
        return RAW_FEATURE_DISPLAY_NAMES.get(rest, rest.replace("_", " "))

    if prefix == "cat":
        # Find longest matching raw categorical feature name
        all_cats = REFERRAL_CATEGORICAL + WORKFLOW_EXTRA_CATEGORICAL
        for col in sorted(all_cats, key=len, reverse=True):
            token = f"{col}_"
            if rest.startswith(token):
                val = rest[len(token):]
                col_label = RAW_FEATURE_DISPLAY_NAMES.get(col, col.replace("_", " "))
                return f"{col_label}: {val}"
    return encoded_name.replace("_", " ")
