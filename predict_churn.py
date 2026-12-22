"""
    python predict_churn.py                    - предсказание для клиентов из списка NEW_CLIENTS ниже
    python predict_churn.py clients.csv        - предсказание для всех клиентов из CSV-файла
                                                 (колонки как в исходном датасете, без churn)
"""
import os
import sys
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.joblib")
PREP_PATH = os.path.join(BASE_DIR, "preprocessing.joblib")

NEW_CLIENTS = [
    {   
        "age": 20, "gender": "Male", "region": "Центр",
        "contract_type": "One year", "tenure_months": 12,
        "internet_service": "Fiber", "tech_support": "Yes",
        "paperless_billing": "Yes", "payment_method": "Electronic check",
        "monthly_charges": 85.0,          
        "support_calls":0, "late_payments": 0, "data_usage_gb": 20.0,
    },
    {   
        "age": 52, "gender": "Female", "region": "Юг",
        "contract_type": "Two year", "tenure_months": 48,
        "internet_service": "DSL", "tech_support": "Yes",
        "paperless_billing": "No", "payment_method": "Card",
        "monthly_charges": 55.0,
        "support_calls": 0, "late_payments": 0, "data_usage_gb": 90.0,
    },
]

ALLOWED = {
    "gender": ["Male", "Female"],
    "region": ["Центр", "Север", "Юг", "Восток", "Запад"],
    "contract_type": ["Month-to-month", "One year", "Two year"],
    "internet_service": ["Fiber", "DSL", "None"],
    "tech_support": ["Yes", "No"],
    "paperless_billing": ["Yes", "No"],
    "payment_method": ["Card", "Bank transfer", "Electronic check", "Cash"],
}
REQUIRED = ["age", "gender", "region", "contract_type", "tenure_months", "internet_service",
            "tech_support", "paperless_billing", "payment_method", "monthly_charges",
            "support_calls", "late_payments", "data_usage_gb"]
ONE_HOT = ["region", "contract_type", "internet_service", "payment_method"]

artifact = joblib.load(MODEL_PATH)
model, threshold, model_columns = artifact["model"], artifact["threshold"], artifact["columns"]
prep = joblib.load(PREP_PATH)


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:

    df = raw.copy()
    df = df.drop(columns=[c for c in ["customer_id", "churn"] if c in df.columns])

    missing = [c for c in REQUIRED if c not in df.columns or df[c].isna().any()]
    if missing:
        raise ValueError(f"Required fields are missing: {missing}")

    if "total_charges" not in df.columns or df["total_charges"].isna().any():
        df["total_charges"] = df["monthly_charges"] * df["tenure_months"]

    df["gender"] = df["gender"].astype(str).str.strip().str.capitalize()
    for col, allowed in ALLOWED.items():
        bad = df.loc[~df[col].isin(allowed), col].unique()
        if len(bad):
            raise ValueError(f"Invalid value '{col}': {list(bad)}. Valid values: {allowed}")

    for col, (low, high) in prep["clip_bounds"].items():
        df[col] = df[col].clip(low, high)

    # coding
    for col in ["gender", "tech_support", "paperless_billing"]:
        df[col] = df[col].map(prep["binary_map"])
    df = pd.get_dummies(df, columns=ONE_HOT, dtype=int)

    # making data have the same presentation as training dataset
    df = df.reindex(columns=model_columns, fill_value=0)

    # mashtabirovanie
    df[prep["scale_cols"]] = prep["scaler"].transform(df[prep["scale_cols"]])
    return df


def risk_label(p: float) -> str:
    if p >= 0.6:
        return "high risk"
    if p >= threshold:
        return "middle risk"
    return "low risk"


def predict(raw: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(preprocess(raw))[:, 1]
    out = raw.copy()
    out["churn_probability"] = proba.round(3)
    out["prediction"] = (proba >= threshold).astype(int)
    out["risk"] = [risk_label(p) for p in proba]
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        clients = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=[""])
        result = predict(clients)
        out_path = os.path.splitext(sys.argv[1])[0] + "_predictions.csv"
        result.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(result[["churn_probability", "prediction", "risk"]].head(20))
        print(f"\nPredictions for {len(result)} clients are saved: {out_path}")
        print(f"Churns predicted: {result['prediction'].sum()} ({result['prediction'].mean():.0%})")
    else:
        result = predict(pd.DataFrame(NEW_CLIENTS))
        print(f"Treshold: {threshold:.2f} (if churn probability higher -> prediction = 1)\n")
        for i, row in result.iterrows():
            verdict = "Will churn" if row["prediction"] == 1 else "Will stay"
            print(f"Client {i + 1}: churn probability {row['churn_probability']:.1%} -> "
                  f"{verdict} ({row['risk']})")
