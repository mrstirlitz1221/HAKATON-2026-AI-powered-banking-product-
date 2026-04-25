
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


DATASET_PATH = "data/credit_scoring_dataset.csv"
NEW_CLIENTS_PATH = "new_clients.csv"
MODEL_PATH = "trained_credit_model.pkl"
PREDICTIONS_PATH = "predictions.csv"
RANDOM_STATE = 42

BASE_FEATURE_COLUMNS: List[str] = [
    "age",
    "monthly_income",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "past_due_30d",
    "inquiries_6m",
]

FEATURE_COLUMNS: List[str] = BASE_FEATURE_COLUMNS + [
    "loan_income_ratio",
    "log_loan",
]

TARGET_COLUMN = "target"


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создает те же признаки, что и в ноутбуке."""
    df = df.copy()
    df["loan_income_ratio"] = df["loan_amount"] / (df["monthly_income"] + 1e-6)
    df["log_loan"] = np.log1p(df["loan_amount"])
    return df


def check_columns(df: pd.DataFrame, columns: List[str]) -> None:
    """Проверяет, что в таблице есть нужные колонки."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            "В CSV не хватает колонок: " + ", ".join(missing)
        )


def find_best_threshold(y_true: pd.Series, probs: np.ndarray) -> Tuple[float, float]:
    """Подбирает лучший threshold по F1, как в ноутбуке."""
    best_thr = 0.5
    best_f1 = 0.0

    for threshold in np.linspace(0.1, 0.9, 50):
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(y_true, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(threshold)

    return best_thr, best_f1


def train_model(dataset_path: str = DATASET_PATH) -> Dict:
    """Обучает финальную модель: MLP + XGBoost ensemble."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Не найден файл {dataset_path}. Положи его рядом с этим .py файлом."
        )

    df = pd.read_csv(dataset_path)
    df = df.drop(columns=["credit_id"], errors="ignore")

    check_columns(df, BASE_FEATURE_COLUMNS + [TARGET_COLUMN])

    df = create_features(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Лучшая одиночная модель из нового ноутбука
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64, 32),
        activation="tanh",
        alpha=1e-5,
        learning_rate_init=1e-4,
        max_iter=500,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )

    # Лучший XGBoost из нового ноутбука
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )

    print("Обучаю MLP...")
    mlp.fit(X_train_scaled, y_train)

    print("Обучаю XGBoost...")
    xgb.fit(X_train, y_train)

    # Вероятности отдельных моделей
    mlp_probs = mlp.predict_proba(X_test_scaled)[:, 1]
    xgb_probs = xgb.predict_proba(X_test)[:, 1]

    # Threshold отдельных моделей, как в ноутбуке
    mlp_threshold, mlp_f1 = find_best_threshold(y_test, mlp_probs)
    xgb_threshold, xgb_f1 = find_best_threshold(y_test, xgb_probs)

    # Финальный ensemble из ноутбука: 60% MLP + 40% XGB
    ensemble_weight_mlp = 0.6
    ensemble_weight_xgb = 0.4
    ensemble_probs = (mlp_probs * ensemble_weight_mlp) + (xgb_probs * ensemble_weight_xgb)
    ensemble_threshold = float((mlp_threshold + xgb_threshold) / 2)
    ensemble_preds = (ensemble_probs >= ensemble_threshold).astype(int)

    metrics = {
        "mlp_f1": float(mlp_f1),
        "mlp_roc_auc": float(roc_auc_score(y_test, mlp_probs)),
        "mlp_pr_auc": float(average_precision_score(y_test, mlp_probs)),
        "mlp_threshold": float(mlp_threshold),
        "xgb_f1": float(xgb_f1),
        "xgb_roc_auc": float(roc_auc_score(y_test, xgb_probs)),
        "xgb_pr_auc": float(average_precision_score(y_test, xgb_probs)),
        "xgb_threshold": float(xgb_threshold),
        "ensemble_f1": float(f1_score(y_test, ensemble_preds)),
        "ensemble_roc_auc": float(roc_auc_score(y_test, ensemble_probs)),
        "ensemble_pr_auc": float(average_precision_score(y_test, ensemble_probs)),
        "ensemble_threshold": float(ensemble_threshold),
    }

    package = {
        "model_type": "MLP + XGBoost ensemble with business rules",
        "mlp": mlp,
        "xgb": xgb,
        "scaler": scaler,
        "base_feature_columns": BASE_FEATURE_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
        "mlp_threshold": float(mlp_threshold),
        "xgb_threshold": float(xgb_threshold),
        "ensemble_threshold": float(ensemble_threshold),
        "ensemble_weight_mlp": ensemble_weight_mlp,
        "ensemble_weight_xgb": ensemble_weight_xgb,
        "metrics": metrics,
    }

    joblib.dump(package, MODEL_PATH)

    print("\nГотово. Модель сохранена:", MODEL_PATH)
    print("\nМетрики на test:")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    return package


def add_risk_columns(df: pd.DataFrame, preds: np.ndarray, probs: np.ndarray, reasons: np.ndarray) -> pd.DataFrame:
    """Добавляет человекочитаемый результат для интерфейса."""
    result = df.copy()
    result["prediction"] = preds
    result["default_probability"] = probs
    result["status_reason"] = reasons

    result["client_class"] = np.where(
        result["prediction"] == 1,
        "1 (default)",
        "0 (non-default)",
    )

    result["risk_level"] = np.select(
        [
            result["default_probability"] < 0.20,
            result["default_probability"] < 0.40,
        ],
        [
            "Низкий риск",
            "Средний риск",
        ],
        default="Высокий риск",
    )

    result["decision"] = np.where(
        result["prediction"] == 1,
        "Кредит лучше отклонить",
        "Кредит можно одобрить",
    )

    return result


def predict_batch(df: pd.DataFrame, package: Dict) -> pd.DataFrame:
    """Делает предсказание для таблицы клиентов."""
    check_columns(df, package["base_feature_columns"])

    df_proc = create_features(df)
    X = df_proc[package["feature_columns"]]

    X_scaled = package["scaler"].transform(X)

    prob_mlp = package["mlp"].predict_proba(X_scaled)[:, 1]
    prob_xgb = package["xgb"].predict_proba(X)[:, 1]

    final_prob = (
        prob_mlp * package["ensemble_weight_mlp"]
        + prob_xgb * package["ensemble_weight_xgb"]
    )

    preds = (final_prob >= package["ensemble_threshold"]).astype(int)

    # Правила здравого смысла из нового ноутбука
    bad_age_mask = (df["age"] < 18) | (df["age"] > 90)
    no_income_mask = (df["monthly_income"] <= 0) & (df["loan_amount"] > 1000)
    final_mask = bad_age_mask | no_income_mask

    preds[final_mask] = 1
    final_prob[final_mask] = 1.0

    reasons = np.array(["Approved by ML"] * len(df), dtype=object)
    reasons[bad_age_mask] = "Reject: Age Policy"
    reasons[no_income_mask] = "Reject: No Income"
    reasons[bad_age_mask & no_income_mask] = "Reject: Age Policy + No Income"

    return add_risk_columns(df, preds, final_prob, reasons)


def load_model(model_path: str = MODEL_PATH) -> Dict:
    """Загружает обученную модель."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Не найден файл {model_path}. Сначала запусти обучение."
        )
    return joblib.load(model_path)


def predict_one_client(client_data: Dict, package: Dict) -> Dict:
    """
    Предсказание для одного клиента.

    Пример client_data:
    {
        "age": 25,
        "monthly_income": 70000,
        "employment_years": 5,
        "loan_amount": 200000,
        "loan_term_months": 24,
        "interest_rate": 20,
        "past_due_30d": 0,
        "inquiries_6m": 1,
    }
    """
    df_one = pd.DataFrame([client_data])
    result = predict_batch(df_one, package)
    return result.iloc[0].to_dict()


def main() -> None:
    package = train_model(DATASET_PATH)

    if os.path.exists(NEW_CLIENTS_PATH):
        print(f"\nНашел {NEW_CLIENTS_PATH}. Делаю предсказания...")
        df_new = pd.read_csv(NEW_CLIENTS_PATH)
        predictions = predict_batch(df_new, package)
        predictions.to_csv(PREDICTIONS_PATH, index=False)
        print("Предсказания сохранены:", PREDICTIONS_PATH)
        print("\nПервые строки результата:")
        print(
            predictions[
                [
                    "age",
                    "monthly_income",
                    "loan_amount",
                    "prediction",
                    "default_probability",
                    "risk_level",
                    "decision",
                    "status_reason",
                ]
            ].head(10)
        )
    else:
        print(f"\nФайл {NEW_CLIENTS_PATH} не найден — обучение выполнено, предсказания не запускались.")


if __name__ == "__main__":
    main()
