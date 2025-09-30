
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

DATA_PATH = Path(r"C:\Users\prans\Downloads\data (1).csv")  # Expect the CSV to be placed next to this script
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(r"C:\Users\prans\Downloads\data (1).csv")
    # Clean common Wisconsin dataset quirks
    if "Unnamed: 32" in df.columns:
        df = df.drop(columns=["Unnamed: 32"])
    # Encode target
    if "diagnosis" not in df.columns:
        raise ValueError("Expected 'diagnosis' column in data.csv")
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    if df["diagnosis"].isna().any():
        raise ValueError("Found labels outside {M,B} in 'diagnosis' after mapping.")
    return df

def get_feature_columns(df):
    cols = list(df.columns)
    # Remove target
    cols.remove("diagnosis")
    # Remove id if present (we don't use it for prediction)
    if "id" in cols:
        cols.remove("id")
    return cols

def main():
    df = load_data()
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df["diagnosis"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, solver="liblinear")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("Accuracy:", round(acc, 4))
    print("ROC-AUC :", round(auc, 4))
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))

    # Save artifacts
    with open(MODELS_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / "feature_order.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    print("Saved models/model.pkl, models/scaler.pkl, models/feature_order.json")

if __name__ == "__main__":
    main()
