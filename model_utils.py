import numpy as np
import pandas as pd


RAW_FEATURES = [
    "age",
    "monthly_income",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "past_due_30d",
    "inquiries_6m",
]


def prepare_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Подготовка признаков.
    Используется и при обучении, и при прогнозе.
    """

    df = raw_df.copy()

    missing = [col for col in RAW_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Не хватает колонок: {missing}")

    df = df[RAW_FEATURES].copy()

    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    eps = 1e-9

    # Финансовые признаки
    df["loan_to_monthly_income"] = df["loan_amount"] / (df["monthly_income"] + eps)
    df["loan_to_annual_income"] = df["loan_amount"] / (df["monthly_income"] * 12 + eps)

    monthly_payment = df["loan_amount"] / df["loan_term_months"].clip(lower=1)
    df["payment_to_income"] = monthly_payment / (df["monthly_income"] + eps)

    # Риск-признаки
    df["interest_x_loan"] = df["interest_rate"] * df["loan_amount"]
    df["interest_x_term"] = df["interest_rate"] * df["loan_term_months"]
    df["past_due_x_interest"] = df["past_due_30d"] * df["interest_rate"]
    df["past_due_x_inquiries"] = df["past_due_30d"] * df["inquiries_6m"]

    # Стабильность клиента
    df["employment_to_age"] = df["employment_years"] / df["age"].clip(lower=1)
    df["income_per_employment_year"] = df["monthly_income"] / (df["employment_years"] + 1)

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def make_decision(prob_default: float, threshold: float) -> dict:
    """
    Банковская логика решения.
    """

    if prob_default < threshold * 0.7:
        return {
            "prediction": 0,
            "risk_level": "Низкий риск",
            "decision": "Кредит можно одобрить",
        }

    if prob_default < threshold:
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