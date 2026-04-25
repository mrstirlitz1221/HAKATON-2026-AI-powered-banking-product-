from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_FEATURE_COLUMNS = [
    "age",
    "monthly_income",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "past_due_30d",
    "inquiries_6m",
]

FEATURE_LABELS = {
    "age": "Возраст клиента",
    "monthly_income": "Месячный доход",
    "employment_years": "Стаж работы",
    "loan_amount": "Сумма кредита",
    "loan_term_months": "Срок кредита",
    "interest_rate": "Процентная ставка",
    "past_due_30d": "Просрочки 30+ дней",
    "inquiries_6m": "Кредитные запросы за 6 месяцев",
}

FEATURE_META = [
    {"name": "age", "label": "Возраст клиента", "type": "number", "min": 0, "max": 120, "step": 1, "default": 35, "suffix": "лет"},
    {"name": "monthly_income", "label": "Месячный доход", "type": "number", "min": 0, "max": 10000000, "step": 1000, "default": 60000, "suffix": "сом"},
    {"name": "employment_years", "label": "Стаж работы", "type": "number", "min": 0, "max": 80, "step": 1, "default": 7, "suffix": "лет"},
    {"name": "loan_amount", "label": "Сумма кредита", "type": "number", "min": 0, "max": 50000000, "step": 10000, "default": 500000, "suffix": "сом"},
    {"name": "loan_term_months", "label": "Срок кредита", "type": "number", "min": 1, "max": 360, "step": 1, "default": 24, "suffix": "мес."},
    {"name": "interest_rate", "label": "Процентная ставка", "type": "number", "min": 0, "max": 150, "step": 0.5, "default": 25, "suffix": "%"},
    {"name": "past_due_30d", "label": "Просрочки 30+ дней", "type": "number", "min": 0, "max": 50, "step": 1, "default": 0, "suffix": "раз"},
    {"name": "inquiries_6m", "label": "Запросы за 6 месяцев", "type": "number", "min": 0, "max": 50, "step": 1, "default": 1, "suffix": "раз"},
]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["loan_income_ratio"] = df["loan_amount"] / (df["monthly_income"] + 1e-6)
    df["log_loan"] = np.log1p(df["loan_amount"].clip(lower=0))
    return df


def json_safe(value: Any) -> Any:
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


def _check_required(data: dict) -> list[str]:
    return [col for col in BASE_FEATURE_COLUMNS if col not in data]


def validate_client_data(data: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    missing = _check_required(data)
    if missing:
        errors.append("Не хватает полей: " + ", ".join(missing))
        return errors, warnings

    try:
        age = float(data["age"])
        income = float(data["monthly_income"])
        employment = float(data["employment_years"])
        loan = float(data["loan_amount"])
        term = float(data["loan_term_months"])
        rate = float(data["interest_rate"])
        past_due = float(data["past_due_30d"])
        inquiries = float(data["inquiries_6m"])
    except (TypeError, ValueError):
        return ["Все поля заявки должны быть числовыми."], warnings

    if age < 18:
        errors.append("Клиент младше 18 лет. Автоматическая кредитная заявка невозможна.")
    if age > 90:
        errors.append("Возраст клиента выше допустимого лимита.")
    if income <= 0:
        errors.append("Месячный доход должен быть больше 0.")
    if employment < 0:
        errors.append("Стаж работы не может быть отрицательным.")
    if employment > max(age - 16, 0):
        warnings.append("Стаж работы выглядит завышенным относительно возраста клиента.")
    if loan <= 0:
        errors.append("Сумма кредита должна быть больше 0.")
    if term <= 0:
        errors.append("Срок кредита должен быть больше 0 месяцев.")
    if term > 360:
        errors.append("Срок кредита слишком большой. Максимум 360 месяцев.")
    if rate <= 0:
        errors.append("Процентная ставка должна быть больше 0.")
    if rate > 100:
        errors.append("Процентная ставка выглядит некорректно.")
    if past_due < 0:
        errors.append("Количество просрочек не может быть отрицательным.")
    if inquiries < 0:
        errors.append("Количество кредитных запросов не может быть отрицательным.")

    if errors:
        return errors, warnings

    monthly_payment = loan / max(term, 1)
    payment_to_income = monthly_payment / income
    loan_to_annual_income = loan / (income * 12)

    if payment_to_income > 1:
        errors.append("Ежемесячный платёж больше месячного дохода клиента.")
    elif payment_to_income > 0.70:
        warnings.append("Очень высокая кредитная нагрузка: платёж больше 70% дохода.")
    elif payment_to_income > 0.50:
        warnings.append("Высокая кредитная нагрузка: платёж больше 50% дохода.")

    if loan_to_annual_income > 10:
        errors.append("Сумма кредита больше 10 годовых доходов клиента.")
    elif loan_to_annual_income > 5:
        warnings.append("Сумма кредита больше 5 годовых доходов клиента.")

    if past_due >= 5:
        warnings.append("У клиента много просрочек 30+ дней.")
    if inquiries >= 10:
        warnings.append("Слишком много кредитных запросов за последние 6 месяцев.")

    return errors, warnings


def build_explanations(data: dict, prob_default: float, warnings: list[str], status_reason: str) -> list[dict]:
    explanations: list[dict] = []
    income = max(float(data.get("monthly_income", 0)), 1)
    loan = float(data.get("loan_amount", 0))
    term = max(float(data.get("loan_term_months", 1)), 1)
    rate = float(data.get("interest_rate", 0))
    employment = float(data.get("employment_years", 0))
    past_due = float(data.get("past_due_30d", 0))
    inquiries = float(data.get("inquiries_6m", 0))

    payment_to_income = (loan / term) / income
    loan_income_ratio = loan / income

    if status_reason and status_reason != "Approved by ML":
        explanations.append({"title": "Policy rule", "impact": "high", "text": status_reason})

    if payment_to_income > 0.7:
        explanations.append({"title": "Кредитная нагрузка", "impact": "high", "text": f"Платёж около {payment_to_income:.0%} от месячного дохода."})
    elif payment_to_income > 0.5:
        explanations.append({"title": "Кредитная нагрузка", "impact": "medium", "text": f"Платёж около {payment_to_income:.0%} от месячного дохода."})
    elif payment_to_income < 0.3 and loan > 0:
        explanations.append({"title": "Кредитная нагрузка", "impact": "positive", "text": "Платёж выглядит комфортным относительно дохода."})

    if loan_income_ratio > 8:
        explanations.append({"title": "Размер кредита", "impact": "high", "text": "Сумма кредита сильно превышает месячный доход."})
    elif loan_income_ratio < 4 and loan > 0:
        explanations.append({"title": "Размер кредита", "impact": "positive", "text": "Сумма кредита умеренная относительно дохода."})

    if rate >= 35:
        explanations.append({"title": "Процентная ставка", "impact": "medium", "text": "Высокая ставка увеличивает риск дефолта."})
    if past_due > 0:
        explanations.append({"title": "Просрочки", "impact": "high", "text": f"Обнаружены просрочки: {past_due:g}."})
    if inquiries >= 5:
        explanations.append({"title": "Кредитные запросы", "impact": "medium", "text": "Много запросов может указывать на повышенную потребность в кредитах."})
    if employment >= 5:
        explanations.append({"title": "Стаж", "impact": "positive", "text": "Стабильный стаж снижает риск."})
    elif employment < 1:
        explanations.append({"title": "Стаж", "impact": "medium", "text": "Низкий стаж повышает неопределённость."})

    if warnings:
        explanations.append({"title": "Ручная проверка", "impact": "medium", "text": "Есть предупреждения, поэтому решение требует внимания сотрудника."})

    if not explanations:
        explanations.append({"title": "ML-score", "impact": "neutral", "text": f"Модель оценила вероятность дефолта в {prob_default:.1%}."})

    return explanations[:6]


class CreditScoringPredictor:
    def __init__(self, model_path: str | os.PathLike[str]):
        model_path = str(model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Не найдена модель: {model_path}")
        self.model_path = model_path
        self.package = joblib.load(model_path)
        self.base_features = self.package.get("base_feature_columns", BASE_FEATURE_COLUMNS)
        self.feature_columns = self.package.get("feature_columns", BASE_FEATURE_COLUMNS + ["loan_income_ratio", "log_loan"])
        self.metrics = json_safe(self.package.get("metrics", {}))
        self.model_type = self.package.get("model_type", "Credit scoring model")
        self.threshold = float(self.package.get("ensemble_threshold", self.package.get("threshold", 0.5)))

    def _model_probability(self, data: dict) -> float:
        df = pd.DataFrame([{col: float(data[col]) for col in self.base_features}])
        df_proc = create_features(df)
        X = df_proc[self.feature_columns]

        if "mlp" in self.package and "xgb" in self.package and "scaler" in self.package:
            x_scaled = self.package["scaler"].transform(X)
            prob_mlp = self.package["mlp"].predict_proba(x_scaled)[:, 1]
            prob_xgb = self.package["xgb"].predict_proba(X)[:, 1]
            weight_mlp = float(self.package.get("ensemble_weight_mlp", 0.6))
            weight_xgb = float(self.package.get("ensemble_weight_xgb", 0.4))
            return float(prob_mlp[0] * weight_mlp + prob_xgb[0] * weight_xgb)

        if "model" in self.package:
            return float(self.package["model"].predict_proba(X)[0, 1])

        raise RuntimeError("Формат модели не поддерживается.")

    def predict(self, client_data: dict) -> dict:
        input_data = {col: float(client_data[col]) for col in BASE_FEATURE_COLUMNS if col in client_data}
        errors, warnings = validate_client_data(input_data)

        if errors:
            prob_default = 1.0
            decision_code = "REJECT"
            prediction = 1
            risk_level = "Высокий риск"
            decision = "Автоматически отклонить / отправить на ручную проверку"
            status_reason = "Policy validation failed"
            automatic_scoring_allowed = False
        else:
            prob_default = self._model_probability(input_data)
            automatic_scoring_allowed = True
            status_reason = "Approved by ML"

            prediction = int(prob_default >= self.threshold)

            if prob_default < 0.20 and not warnings:
                risk_level = "Низкий риск"
                decision = "Кредит можно одобрить"
                decision_code = "APPROVE"
            elif prob_default < self.threshold:
                risk_level = "Средний риск"
                decision = "Нужна ручная проверка"
                decision_code = "MANUAL_REVIEW"
            else:
                risk_level = "Высокий риск"
                decision = "Кредит лучше отклонить"
                decision_code = "REJECT"

            if warnings and decision_code == "APPROVE":
                decision = "Нужна ручная проверка"
                decision_code = "MANUAL_REVIEW"
                risk_level = "Средний риск"

        prob_non_default = 1 - prob_default
        explanations = build_explanations(input_data, prob_default, warnings, status_reason)

        return {
            "automatic_scoring_allowed": automatic_scoring_allowed,
            "probability_default": round(float(prob_default), 6),
            "probability_default_percent": round(float(prob_default) * 100, 2),
            "probability_non_default": round(float(prob_non_default), 6),
            "probability_non_default_percent": round(float(prob_non_default) * 100, 2),
            "threshold": round(self.threshold, 6),
            "threshold_percent": round(self.threshold * 100, 2),
            "prediction": int(prediction),
            "prediction_label": "default" if prediction == 1 else "non-default",
            "risk_level": risk_level,
            "decision": decision,
            "decision_code": decision_code,
            "status_reason": status_reason,
            "validation_errors": errors,
            "warnings": warnings,
            "explanations": explanations,
            "input_data": input_data,
            "model_type": self.model_type,
        }

    def model_info(self) -> dict:
        return {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "metrics": self.metrics,
            "base_feature_columns": self.base_features,
            "feature_columns": self.feature_columns,
            "model_path": self.model_path,
        }


@lru_cache
def get_predictor() -> CreditScoringPredictor:
    root = Path(__file__).resolve().parents[1]
    model_path = root / "saved_models" / "trained_credit_model.pkl"
    return CreditScoringPredictor(model_path)
