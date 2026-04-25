from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile


#.\run.bat
#.\run_bot.bat


import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from db import (
    clear_applications,
    create_application,
    dashboard,
    find_application,
    get_application,
    init_db,
    list_applications,
    report_summary,
)
from ml.predictor import BASE_FEATURE_COLUMNS, FEATURE_META, get_predictor

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
TEMPLATE_DIR = PROJECT_DIR / "frontend" / "templates"
STATIC_DIR = PROJECT_DIR / "frontend" / "static"

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)


@app.before_request
def _ensure_db() -> None:
    init_db()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    predictor = get_predictor()
    return jsonify({
        "status": "ok",
        "service": "credit-scoring-flask-api",
        "database": "sqlite",
        "model_loaded": True,
        "model_type": predictor.model_type,
    })


@app.get("/api/features")
def features():
    return jsonify({"features": FEATURE_META})


@app.get("/api/model-info")
def model_info():
    return jsonify(get_predictor().model_info())


@app.get("/api/dashboard")
def dashboard_api():
    return jsonify(dashboard())


@app.get("/api/report")
def report_api():
    return jsonify(report_summary())


@app.get("/api/export")
def export_api():
    rows = list_applications(limit=100000)
    columns = [
        "id", "created_at", "applicant_name", "personal_number", "age", "monthly_income",
        "employment_years", "loan_amount", "loan_term_months", "interest_rate",
        "past_due_30d", "inquiries_6m", "probability_default", "probability_non_default",
        "prediction_label", "risk_level", "decision", "decision_code", "status_reason",
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=columns)
    else:
        df = df[[c for c in columns if c in df.columns]]

    tmp = NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp.close()
    with pd.ExcelWriter(tmp.name, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="applications")
        pd.DataFrame([report_summary()]).to_excel(writer, index=False, sheet_name="summary")

    return send_file(
        tmp.name,
        as_attachment=True,
        download_name="credit_scoring_report.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/api/score")
def score_application():
    payload = request.get_json(silent=True) or {}
    applicant_name = payload.pop("applicant_name", None)
    personal_number = str(payload.pop("personal_number", "")).strip()

    if not personal_number:
        return jsonify({"error": "ПИН клиента обязателен."}), 400

    missing = [col for col in BASE_FEATURE_COLUMNS if col not in payload]
    if missing:
        return jsonify({"error": "Не хватает полей: " + ", ".join(missing)}), 400

    result = get_predictor().predict(payload)
    record = create_application(applicant_name, personal_number, result["input_data"], result)

    response = dict(result)
    response["application_id"] = record["id"]
    response["personal_number"] = personal_number
    response["created_at"] = record["created_at"]
    return jsonify(response)


@app.get("/api/applications")
def applications_api():
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        limit = 50
    limit = max(1, min(limit, 100000))
    return jsonify(list_applications(limit=limit))


@app.get("/api/applications/find/<query>")
def application_find_api(query: str):
    item = find_application(query)
    if item is None:
        return jsonify({"error": "Application not found"}), 404
    return jsonify(item)


@app.get("/api/applications/<application_id>")
def application_detail_api(application_id: str):
    item = get_application(application_id)
    if item is None:
        return jsonify({"error": "Application not found"}), 404
    return jsonify(item)


@app.delete("/api/applications")
def clear_applications_api():
    deleted = clear_applications()
    return jsonify({"deleted": deleted})


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)
