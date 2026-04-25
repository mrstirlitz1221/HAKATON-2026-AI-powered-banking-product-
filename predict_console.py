from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/credit_scoring_package.joblib")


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


def prepare_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df[RAW_FEATURES].copy()

    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    eps = 1e-9

    df["loan_to_monthly_income"] = df["loan_amount"] / (df["monthly_income"] + eps)
    df["loan_to_annual_income"] = df["loan_amount"] / (df["monthly_income"] * 12 + eps)

    monthly_payment = df["loan_amount"] / df["loan_term_months"].clip(lower=1)
    df["payment_to_income"] = monthly_payment / (df["monthly_income"] + eps)

    df["interest_x_loan"] = df["interest_rate"] * df["loan_amount"]
    df["interest_x_term"] = df["interest_rate"] * df["loan_term_months"]
    df["past_due_x_interest"] = df["past_due_30d"] * df["interest_rate"]
    df["past_due_x_inquiries"] = df["past_due_30d"] * df["inquiries_6m"]

    df["employment_to_age"] = df["employment_years"] / df["age"].clip(lower=1)
    df["income_per_employment_year"] = df["monthly_income"] / (df["employment_years"] + 1)

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def ask_number(label: str, default_value: float) -> float:
    while True:
        user_input = input(f"{label} [{default_value:.2f}]: ").strip()

        if user_input == "":
            return float(default_value)

        user_input = user_input.replace(",", ".")

        try:
            return float(user_input)
        except ValueError:
            print("Ошибка: введите число. Например: 30000 или 12.5")


def validate_client_data(data: dict) -> tuple[bool, list[str], list[str]]:
    """
    Возвращает:
    is_valid — можно ли отправлять в модель
    errors — критические ошибки
    warnings — предупреждения
    """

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

    # Критические проверки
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

    # Если уже есть критические ошибки, дальше считать риск-показатели опасно
    if errors:
        return False, errors, warnings

    monthly_payment = loan_amount / loan_term_months
    payment_to_income = monthly_payment / monthly_income
    loan_to_annual_income = loan_amount / (monthly_income * 12)

    # Бизнес-правила
    if payment_to_income > 1:
        errors.append(
            "Ежемесячный платёж больше месячного дохода клиента. "
            "Такую заявку нельзя автоматически одобрять."
        )

    elif payment_to_income > 0.7:
        warnings.append(
            "Очень высокая кредитная нагрузка: платёж больше 70% дохода."
        )

    elif payment_to_income > 0.5:
        warnings.append(
            "Высокая кредитная нагрузка: платёж больше 50% дохода."
        )

    if loan_to_annual_income > 10:
        errors.append(
            "Сумма кредита больше 10 годовых доходов клиента. "
            "Заявка выглядит слишком рискованной."
        )

    elif loan_to_annual_income > 5:
        warnings.append(
            "Сумма кредита больше 5 годовых доходов клиента."
        )

    if past_due_30d >= 5:
        warnings.append(
            "У клиента много просрочек. Требуется дополнительная проверка."
        )

    if inquiries_6m >= 10:
        warnings.append(
            "Слишком много кредитных запросов за последние 6 месяцев."
        )

    return len(errors) == 0, errors, warnings


def check_out_of_distribution(data: dict, stats: dict) -> list[str]:
    """
    Проверяет, сильно ли введённые данные отличаются от обучающего датасета.
    Это не ошибка, но повод не доверять модели на 100%.
    """

    warnings = []

    for feature in RAW_FEATURES:
        value = data[feature]
        min_value = stats[feature]["min"]
        max_value = stats[feature]["max"]

        if value < min_value:
            warnings.append(
                f"{FEATURE_LABELS[feature]} ниже минимального значения в обучающих данных "
                f"({value} < {min_value})."
            )

        if value > max_value:
            warnings.append(
                f"{FEATURE_LABELS[feature]} выше максимального значения в обучающих данных "
                f"({value} > {max_value})."
            )

    return warnings


def get_decision(prob_default: float, threshold: float, warnings: list[str]):
    if warnings:
        return {
            "class": 0 if prob_default < threshold else 1,
            "risk": "Средний риск" if prob_default < threshold else "Высокий риск",
            "decision": "Нужна ручная проверка",
        }

    if prob_default < threshold * 0.7:
        return {
            "class": 0,
            "risk": "Низкий риск",
            "decision": "Кредит можно одобрить",
        }

    if prob_default < threshold:
        return {
            "class": 0,
            "risk": "Средний риск",
            "decision": "Нужна ручная проверка",
        }

    return {
        "class": 1,
        "risk": "Высокий риск",
        "decision": "Отказать или отправить на дополнительную проверку",
    }


def make_bar(value: float, length: int = 30) -> str:
    value = max(0, min(1, value))
    filled = int(value * length)
    empty = length - filled
    return "█" * filled + "░" * empty


def main():
    if not MODEL_PATH.exists():
        print("Ошибка: модель не найдена.")
        print("Сначала запусти:")
        print("python train_model.py")
        return

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    threshold = float(package["threshold"])
    model_features = package["model_features"]
    raw_feature_stats = package["raw_feature_stats"]

    print("=" * 60)
    print("CREDIT SCORING SYSTEM")
    print("Мини-версия в терминале")
    print("=" * 60)

    print("\nВведите данные клиента.")
    print("Можно нажать Enter, чтобы взять медианное значение из датасета.\n")

    client_data = {}

    for feature in RAW_FEATURES:
        label = FEATURE_LABELS[feature]
        default_value = raw_feature_stats[feature]["median"]
        client_data[feature] = ask_number(label, default_value)

    is_valid, errors, warnings = validate_client_data(client_data)

    # Проверка на выход за пределы обучающих данных
    ood_warnings = check_out_of_distribution(client_data, raw_feature_stats)
    warnings.extend(ood_warnings)

    if not is_valid:
        print("\n" + "=" * 60)
        print("ЗАЯВКА НЕ ПРОШЛА ПРОВЕРКУ ДАННЫХ")
        print("=" * 60)

        print("\nОбнаружены критические ошибки:")

        for error in errors:
            print(f"- {error}")

        print("\nРешение: автоматический скоринг невозможен.")
        print("Итог: отказ / ручная проверка.")

        print("\nВведённые данные клиента:")
        for feature, value in client_data.items():
            print(f"{FEATURE_LABELS[feature]}: {value}")

        return

    raw_df = pd.DataFrame([client_data])

    X = prepare_features(raw_df)
    X = X[model_features]

    prob_default = float(model.predict_proba(X)[0][1])
    prob_non_default = 1 - prob_default

    result = get_decision(prob_default, threshold, warnings)

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ СКОРИНГА")
    print("=" * 60)

    print(f"\nВероятность дефолта: {prob_default:.2%}")
    print(make_bar(prob_default), f"{prob_default:.2%}")

    print(f"\nВероятность успешного возврата: {prob_non_default:.2%}")
    print(make_bar(prob_non_default), f"{prob_non_default:.2%}")

    print(f"\nПорог решения модели: {threshold:.2%}")

    print("\nИтог:")
    print(f"Класс клиента: {result['class']} ({'default' if result['class'] == 1 else 'non-default'})")
    print(f"Уровень риска: {result['risk']}")
    print(f"Решение: {result['decision']}")

    if warnings:
        print("\nПредупреждения:")
        for warning in warnings:
            print(f"- {warning}")

    print("\nВведённые данные клиента:")
    for feature, value in client_data.items():
        print(f"{FEATURE_LABELS[feature]}: {value}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()