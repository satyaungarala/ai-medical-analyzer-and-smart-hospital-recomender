"""Flask web application for Enhanced Organ Donor Selection & Multi-Organ Prediction."""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache

import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)

from ml.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    MODEL_LABELS,
    MODEL_NAMES,
    MODES,
    TASKS,
)
from ml.db import (
    delete_prediction,
    get_prediction,
    init_db,
    list_predictions,
    save_prediction,
)
from ml.explain import (
    load_eda_summary,
    load_metadata,
    load_sample_cases,
    predict_and_explain,
)
from ml.reports import (
    DISCLAIMER_TEXT,
    build_benchmark_pdf,
    build_prediction_html,
    build_prediction_pdf,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "organ-predict-research-prototype-key")

init_db()


def _artifacts_ready() -> bool:
    return (ARTIFACTS_DIR / "metadata.json").exists() and (ARTIFACTS_DIR / "eda_summary.json").exists()


@app.context_processor
def inject_globals():
    return {
        "disclaimer_text": DISCLAIMER_TEXT,
        "artifacts_ready": _artifacts_ready(),
        "tasks_cfg": TASKS,
        "modes_cfg": MODES,
        "model_names": MODEL_NAMES,
        "model_labels": MODEL_LABELS,
    }


@lru_cache(maxsize=1)
def _load_preview_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, low_memory=False)


# ================= PAGES =================
@app.route("/")
def index():
    if not _artifacts_ready():
        return render_template("not_trained.html")
    meta = load_metadata()
    eda = load_eda_summary()
    recent = list_predictions(limit=5)
    return render_template("index.html", meta=meta, eda=eda, recent=recent)


@app.route("/dataset")
def dataset_view():
    if not _artifacts_ready():
        return render_template("not_trained.html")
    eda = load_eda_summary()

    per_page = 25
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1

    raw_df = _load_preview_df()
    total_rows = len(raw_df)
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    end = min(start + per_page, total_rows)

    # Show compact readable preview (exclude raw PatientID for cleaner privacy hygiene? keep masked/as-is columns)
    preview_cols = [
        "OPO", "Age", "Gender", "Race", "brain_death",
        "Cause_of_Death_UNOS", "Mechanism_of_Death", "HeightIn", "WeightKg",
        "approached", "authorized", "procured", "transplanted",
        "Referral_Year", "ABO_BloodType",
        "outcome_heart", "outcome_liver", "outcome_kidney_left", "outcome_kidney_right",
    ]
    preview_cols = [c for c in preview_cols if c in raw_df.columns]
    sample_df = raw_df.iloc[start:end][preview_cols].fillna("—")

    return render_template(
        "dataset.html",
        eda=eda,
        preview_cols=preview_cols,
        preview_rows=sample_df.values.tolist(),
        page=page,
        total_pages=total_pages,
        showing_from=start + 1,
        showing_to=end,
    )


@app.route("/models")
def models_view():
    if not _artifacts_ready():
        return render_template("not_trained.html")
    meta = load_metadata()
    task_key = request.args.get("task", "donor_selection")
    mode_key = request.args.get("mode", "referral")
    if task_key not in meta["tasks"]:
        task_key = "donor_selection"
    if mode_key not in meta["modes"]:
        mode_key = "referral"

    exp = meta["experiments"][task_key][mode_key]
    return render_template(
        "models.html",
        meta=meta,
        task_key=task_key,
        mode_key=mode_key,
        exp=exp,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict_view():
    if not _artifacts_ready():
        return render_template("not_trained.html")
    eda = load_eda_summary()
    samples = load_sample_cases()
    dropdowns = eda["dropdown_options"]

    result = None
    form_data = {
        "mode": request.args.get("mode", "referral"),
        "model": "BEST",
        "Age": "45",
        "HeightIn": "68",
        "WeightKg": "78",
        "BMI": "",
        "Gender": "M",
        "Race": "White / Caucasian",
        "OPO": "OPO1",
        "brain_death": "1",
        "Cause_of_Death_UNOS": "CVA/Stroke",
        "Mechanism_of_Death": "ICH/Stroke",
        "Circumstances_of_Death": "Natural Causes",
        "Tissue_Referral": "1",
        "Eye_Referral": "1",
        "Referral_Year": "2021",
        "Referral_Month": "6",
        "Referral_DayofWeek": "Wednesday",
        "Referral_Hour": "12",
        "approached": "1",
        "authorized": "1",
        "ABO_BloodType": "O",
        "ABO_Rh": "Positive",
        "ref_to_approach_hours": "24",
        "approach_to_auth_hours": "4",
    }

    if request.method == "POST":
        mode_key = request.form.get("mode", "referral")
        if mode_key not in MODES:
            mode_key = "referral"
        selected_model = request.form.get("model", "BEST").upper()
        if selected_model not in (["BEST"] + MODEL_NAMES):
            selected_model = "BEST"

        for k in list(form_data.keys()):
            if k in request.form:
                form_data[k] = request.form.get(k, "")
        # Handle unchecked checkboxes cleanly
        for cb in ("brain_death", "Tissue_Referral", "Eye_Referral", "approached", "authorized"):
            form_data[cb] = request.form.get(cb, "0")

        try:
            result = predict_and_explain(form_data, mode_key=mode_key, selected_model=selected_model)
            pred_id = save_prediction(result)
            result["prediction_id"] = pred_id
            result["created_at"] = get_prediction(pred_id)["created_at"]
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "error")

    return render_template(
        "predict.html",
        dropdowns=dropdowns,
        samples=samples,
        form_data=form_data,
        result=result,
    )


@app.route("/prediction/<pred_id>")
def prediction_detail(pred_id: str):
    if not _artifacts_ready():
        return render_template("not_trained.html")
    record = get_prediction(pred_id)
    if not record:
        abort(404)
    eda = load_eda_summary()
    samples = load_sample_cases()
    form_data = {k: ("" if v is None else str(v)) for k, v in record.get("raw_input_values", {}).items()}
    form_data["mode"] = record["mode_key"]
    form_data["model"] = record["requested_model"]
    return render_template(
        "predict.html",
        dropdowns=eda["dropdown_options"],
        samples=samples,
        form_data=form_data,
        result=record,
    )


@app.route("/history")
def history_view():
    records = list_predictions(limit=100)
    return render_template("history.html", records=records)


@app.route("/prediction/<pred_id>/delete", methods=["POST"])
def prediction_delete(pred_id: str):
    delete_prediction(pred_id)
    flash("Saved prediction removed.", "success")
    return redirect(url_for("history_view"))


# ================= ARTIFACTS & REPORTS =================
@app.route("/artifacts/<path:filename>")
def serve_artifact(filename: str):
    target = (ARTIFACTS_DIR / filename).resolve()
    if not str(target).startswith(str(ARTIFACTS_DIR.resolve())) or not target.exists():
        abort(404)
    return send_from_directory(ARTIFACTS_DIR, filename)


@app.route("/report/prediction/<pred_id>/pdf")
def report_prediction_pdf(pred_id: str):
    record = get_prediction(pred_id)
    if not record:
        abort(404)
    pdf_bytes = build_prediction_pdf(record)
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"organpredict_report_{pred_id}.pdf",
    )


@app.route("/report/prediction/<pred_id>/html")
def report_prediction_html(pred_id: str):
    record = get_prediction(pred_id)
    if not record:
        abort(404)
    doc_html = build_prediction_html(record)
    return Response(
        doc_html,
        mimetype="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="organpredict_report_{pred_id}.html"'},
    )


@app.route("/report/prediction/<pred_id>/json")
def report_prediction_json(pred_id: str):
    record = get_prediction(pred_id)
    if not record:
        abort(404)
    # Strip base64 chart bloat only if client asks ?compact=1
    payload = dict(record)
    if request.args.get("compact") == "1":
        for tk in ("donor_selection", "multi_organ"):
            payload[tk] = {k: v for k, v in payload[tk].items() if k != "shap_chart_b64"}
    return Response(
        json.dumps(payload, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="organpredict_report_{pred_id}.json"'},
    )


@app.route("/report/benchmark/pdf")
def report_benchmark_pdf():
    if not _artifacts_ready():
        abort(404)
    pdf_bytes = build_benchmark_pdf(load_metadata(), load_eda_summary())
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="organpredict_orchid_benchmark.pdf",
    )


@app.route("/report/benchmark/json")
def report_benchmark_json():
    if not _artifacts_ready():
        abort(404)
    return send_file(
        ARTIFACTS_DIR / "metadata.json",
        mimetype="application/json",
        as_attachment=True,
        download_name="organpredict_benchmark_metrics.json",
    )


# ================= JSON APIs =================
@app.route("/api/metrics")
def api_metrics():
    if not _artifacts_ready():
        return jsonify({"error": "Models not trained yet."}), 503
    return jsonify(load_metadata())


@app.route("/api/sample/<mode_key>/<sample_key>")
def api_sample(mode_key: str, sample_key: str):
    if not _artifacts_ready():
        return jsonify({"error": "Models not trained yet."}), 503
    samples = load_sample_cases().get(mode_key, [])
    for s in samples:
        if s["key"] == sample_key:
            return jsonify(s)
    return jsonify({"error": "Sample not found."}), 404


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not _artifacts_ready():
        return jsonify({"error": "Models not trained yet."}), 503
    body = request.get_json(silent=True) or {}
    mode_key = body.get("mode", "referral")
    selected_model = str(body.get("model", "BEST")).upper()
    features = body.get("features", body)
    try:
        res = predict_and_explain(features, mode_key=mode_key, selected_model=selected_model)
        pred_id = save_prediction(res)
        res["prediction_id"] = pred_id
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
