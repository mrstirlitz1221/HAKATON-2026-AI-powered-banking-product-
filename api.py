from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

from model_utils import RAW_FEATURES, prepare_features


MODEL_PATH = Path("models/credit_scoring_package.joblib")


FEATURE_LABELS = {
    "age": "Возраст клиента",
    "monthly_income": "Месячный доход",
    "employment_years": "Стаж работы, лет",
    "loan_amount": "Сумма кредита",
    "loan_term_months": "Срок кредита, месяцев",
    "interest_rate": "Процентная ставка, %",
    "past_due_30d": "Количество просрочек 30+ дней",
    "inquiries_6m": "Количество кредитных запросов за 6 месяцев",
}


app = FastAPI(
    title="Credit Scoring API",
    description="Backend API для оценки кредитного риска клиента",
    version="1.0.0",
)


class ClientApplication(BaseModel):
    age: float = Field(..., example=35)
    monthly_income: float = Field(..., example=60000)
    employment_years: float = Field(..., example=7)
    loan_amount: float = Field(..., example=500000)
    loan_term_months: float = Field(..., example=24)
    interest_rate: float = Field(..., example=25)
    past_due_30d: float = Field(..., example=0)
    inquiries_6m: float = Field(..., example=1)


def load_model_package() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. Сначала запусти python train_model.py"
        )

    return joblib.load(MODEL_PATH)


package = load_model_package()

model = package["model"]
threshold = float(package["threshold"])
model_features = package["model_features"]
raw_feature_stats = package["raw_feature_stats"]


def json_safe(value: Any):
    if isinstance(value, dict):
        return {key: json_safe(val) for key, val in value.items()}

    if isinstance(value, list):
        return [json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [json_safe(item) for item in value]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    return value


def validate_client_data(data: dict) -> tuple[bool, list[str], list[str]]:
    errors = []
    warnings = []

    age = data["age"]
    monthly_income = data["monthly_income"]
    employment_years = data["employment_years"]
    loan_amount = data["loan_amount"]
    loan_term_months = data["loan_term_months"]
    interest_rate = data["interest_rate"]
    past_due_30d = data["past_due_30d"]
    inquiries_6m = data["inquiries_6m"]

    if age < 18:
        errors.append("Клиент младше 18 лет. Кредитная заявка невозможна.")

    if age > 90:
        errors.append("Возраст клиента выглядит некорректно.")

    if monthly_income <= 0:
        errors.append("Месячный доход должен быть больше 0.")

    if employment_years < 0:
        errors.append("Стаж работы не может быть отрицательным.")

    if employment_years > max(age - 16, 0):
        errors.append("Стаж работы не может быть больше реального трудового возраста клиента.")

    if loan_amount <= 0:
        errors.append("Сумма кредита должна быть больше 0.")

    if loan_term_months <= 0:
        errors.append("Срок кредита должен быть больше 0 месяцев.")

    if loan_term_months > 360:
        errors.append("Срок кредита слишком большой. Максимум 360 месяцев.")

    if interest_rate <= 0:
        errors.append("Процентная ставка должна быть больше 0.")

    if interest_rate > 100:
        errors.append("Процентная ставка выглядит некорректно.")

    if past_due_30d < 0:
        errors.append("Количество просрочек не может быть отрицательным.")

    if inquiries_6m < 0:
        errors.append("Количество кредитных запросов не может быть отрицательным.")

    if errors:
        return False, errors, warnings

    monthly_payment = loan_amount / loan_term_months
    payment_to_income = monthly_payment / monthly_income
    loan_to_annual_income = loan_amount / (monthly_income * 12)

    if payment_to_income > 1:
        errors.append(
            "Ежемесячный платёж больше месячного дохода клиента. "
            "Такую заявку нельзя автоматически одобрять."
        )

    elif payment_to_income > 0.7:
        warnings.append("Очень высокая кредитная нагрузка: платёж больше 70% дохода.")

    elif payment_to_income > 0.5:
        warnings.append("Высокая кредитная нагрузка: платёж больше 50% дохода.")

    if loan_to_annual_income > 10:
        errors.append(
            "Сумма кредита больше 10 годовых доходов клиента. "
            "Заявка выглядит слишком рискованной."
        )

    elif loan_to_annual_income > 5:
        warnings.append("Сумма кредита больше 5 годовых доходов клиента.")

    if past_due_30d >= 5:
        warnings.append("У клиента много просрочек. Требуется дополнительная проверка.")

    if inquiries_6m >= 10:
        warnings.append("Слишком много кредитных запросов за последние 6 месяцев.")

    return len(errors) == 0, errors, warnings


def check_out_of_distribution(data: dict, stats: dict) -> list[str]:
    warnings = []

    monthly_income = data["monthly_income"]
    loan_amount = data["loan_amount"]
    loan_term_months = data["loan_term_months"]
    interest_rate = data["interest_rate"]
    past_due_30d = data["past_due_30d"]
    inquiries_6m = data["inquiries_6m"]

    if monthly_income > stats["monthly_income"]["max"] * 3:
        warnings.append(
            "Месячный доход сильно выше значений из обучающего датасета. "
            "Результат модели стоит проверить вручную."
        )

    if loan_amount > stats["loan_amount"]["max"] * 3:
        warnings.append(
            "Сумма кредита сильно выше значений из обучающего датасета. "
            "Результат модели стоит проверить вручную."
        )

    if loan_term_months > stats["loan_term_months"]["max"] * 2:
        warnings.append("Срок кредита сильно выше значений из обучающего датасета.")

    if interest_rate > stats["interest_rate"]["max"] * 1.5:
        warnings.append("Процентная ставка сильно выше значений из обучающего датасета.")

    if past_due_30d > stats["past_due_30d"]["max"] * 2 and past_due_30d >= 3:
        warnings.append("Количество просрочек сильно выше значений из обучающего датасета.")

    if inquiries_6m > stats["inquiries_6m"]["max"] * 2 and inquiries_6m >= 5:
        warnings.append("Количество кредитных запросов сильно выше значений из обучающего датасета.")

    return warnings


def get_decision(prob_default: float, threshold_value: float, warnings: list[str]) -> dict:
    if warnings:
        return {
            "prediction": 0 if prob_default < threshold_value else 1,
            "risk_level": "Средний риск" if prob_default < threshold_value else "Высокий риск",
            "decision": "Нужна ручная проверка",
        }

    if prob_default < threshold_value * 0.7:
        return {
            "prediction": 0,
            "risk_level": "Низкий риск",
            "decision": "Кредит можно одобрить",
        }

    if prob_default < threshold_value:
        return {
            "prediction": 0,
            "risk_level": "Средний риск",
            "decision": "Нужна ручная проверка",
        }

    return {
        "prediction": 1,
        "risk_level": "Высокий риск",
        "decision": "Отказать или отправить на дополнительную проверку",
    }


@app.get("/")
def root():
    return {
        "service": "Credit Scoring API",
        "status": "running",
        "model_name": package.get("model_name"),
        "selection_metric": package.get("selection_metric", "unknown"),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": str(MODEL_PATH),
    }


@app.get("/metrics")
def metrics():
    return json_safe({
        "model_name": package.get("model_name"),
        "selection_metric": package.get("selection_metric"),
        "threshold": threshold,
        "metrics": package.get("metrics"),
        "comparison": package.get("comparison"),
        "feature_importance": package.get("feature_importance"),
        "trained_at": package.get("trained_at"),
    })


@app.post("/predict")
def predict(application: ClientApplication):
    client_data = application.model_dump()

    is_valid, errors, warnings = validate_client_data(client_data)

    ood_warnings = check_out_of_distribution(client_data, raw_feature_stats)
    warnings.extend(ood_warnings)

    if not is_valid:
        return {
            "automatic_scoring_allowed": False,
            "probability_default": None,
            "probability_non_default": None,
            "threshold": threshold,
            "prediction": None,
            "risk_level": "Некорректная заявка",
            "decision": "Автоматический скоринг невозможен. Отказ или ручная проверка.",
            "validation_errors": errors,
            "warnings": warnings,
            "input_data": client_data,
        }

    raw_df = pd.DataFrame([client_data])
    X = prepare_features(raw_df)
    X = X[model_features]

    prob_default = float(model.predict_proba(X)[0][1])
    prob_non_default = 1 - prob_default

    result = get_decision(prob_default, threshold, warnings)

    return {
        "automatic_scoring_allowed": True,
        "probability_default": round(prob_default, 6),
        "probability_default_percent": round(prob_default * 100, 2),
        "probability_non_default": round(prob_non_default, 6),
        "probability_non_default_percent": round(prob_non_default * 100, 2),
        "threshold": round(threshold, 6),
        "threshold_percent": round(threshold * 100, 2),
        "prediction": result["prediction"],
        "prediction_label": "default" if result["prediction"] == 1 else "non-default",
        "risk_level": result["risk_level"],
        "decision": result["decision"],
        "validation_errors": errors,
        "warnings": warnings,
        "input_data": client_data,
        "model_name": package.get("model_name"),
        "selection_metric": package.get("selection_metric"),
    }