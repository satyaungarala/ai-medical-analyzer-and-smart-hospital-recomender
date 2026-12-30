# Enhanced ML-Based Donor Selection & Multi-Organ Transplantation Prediction System (Flask)

Research prototype built on the **ORCHID referrals dataset** (`../media/referrals.csv`, 133,101 rows, 38 columns), living cleanly alongside the original Django project without modifying it.

> **Disclaimer:** This system is strictly a **research prototype** for educational and analytical use. It must **not** replace medical professionals, clinical judgment, or organ allocation decisions.

## Key Capabilities

- **Core Tasks**
  1. **Donor Selection** (`procured == True`; 9,502 / 133,101 = 7.14%)
  2. **Multi-Organ Transplantation** (`count(outcome_* == 'Transplanted') >= 2`; 7,536 / 133,101 = 5.66%, 84.0% of transplanted donors)
- **Two Feature Modes (Explicit Leakage Controls)**
  - **Referral Stage (Leakage-Free, default):** Clinical, demographic, and referral-context features only. Excludes `approached`, `authorized`, `Procured_Year`, `time_procured`, all 8 `outcome_*` columns, and heavily downstream-missing blood typing (`ABO_BloodType`, `ABO_Rh` — 93–97% missing in non-procured vs 0–47% in procured).
  - **Workflow Stage (Post-Approach / Auth, optional):** Adds `approached`, `authorized`, `ABO_BloodType`, `ABO_Rh`, and pre-procurement timing intervals (`ref_to_approach_hours`, `approach_to_auth_hours`). Direct targets and outcomes remain strictly excluded.
- **Four ML Algorithms**
  - Logistic Regression (`LR`)
  - Random Forest (`RF`)
  - XGBoost (`XGB`)
  - Artificial Neural Network (`ANN` — `sklearn.neural_network.MLPClassifier`, 64–32 ReLU, Adam, early stopping)
- **Proper Evaluation**
  - Stratified 70 / 10 / 20 train / validation / test split
  - Preprocessing fitted strictly on the training split (`ColumnTransformer` + `Pipeline`)
  - F1-optimal threshold selected on the **validation** split; metrics reported on untouched **test** split
  - Best model selected by **ROC-AUC** (with PR-AUC, Brier, Accuracy, Precision, Recall, Specificity, F1, Confusion Matrix)
- **SHAP Explainability**
  - Global feature importance (mean |SHAP| bar & beeswarm summary plots + per-model top-15 tables for LR, RF, XGB, and ANN)
  - Per-prediction local SHAP diverging contribution chart & positive/negative driver breakdown
- **Flask Web App & Reports**
  - Dashboard (`/`), ORCHID EDA & Missingness Audit (`/dataset`), Model Benchmarks & Global SHAP (`/models`), Dual-Task Predictor (`/predict`), Prediction History (`/history`)
  - Downloadable **PDF** (ReportLab), **standalone HTML**, and **JSON** reports for individual predictions and the full model benchmark
  - REST API: `POST /api/predict`, `GET /api/metrics`, `GET /api/sample/<mode>/<key>`

## Quick Start (Windows PowerShell)

```powershell
cd flask_app
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ml.train
.\.venv\Scripts\python.exe app.py
```

Then open `http://127.0.0.1:5000`.
