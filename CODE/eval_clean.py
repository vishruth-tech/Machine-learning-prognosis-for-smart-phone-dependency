"""Reproducible leak-free evaluation across 501 behavioral survey records."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample


def load_clean_dataset() -> tuple[pd.DataFrame, pd.Series]:
    csv_path = Path(__file__).resolve().parent / "model" / "smartphone_de.csv"
    df = pd.read_csv(csv_path).ffill()

    df["Gender :"] = (
        df["Gender :"]
        .str.strip()
        .str.capitalize()
        .replace({"MALE": "Male", "Yes": "Other", "Prefer not to say": "Other"})
        .map({"Male": 0, "Female": 1, "Other": 2})
    )
    df = df.drop(["Timestamp", "Full Name :"], axis=1)
    df["When your phone's battery dies out, do you run for the charger?"] = (
        df["When your phone's battery dies out, do you run for the charger?"]
        .str.strip()
        .replace({"Yes;No": "Yes", "": "No"})
    )
    df["Does your phone's battery last a day?"] = df[
        "Does your phone's battery last a day?"
    ].map({"Yes": 1, "No": 0})
    df = pd.get_dummies(df, columns=["Does your phone's battery last a day?"], drop_first=True)

    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype) == "str":
            df[col] = df[col].astype(str).str.strip().str.capitalize().astype("category").cat.codes
        elif df[col].dtype == "bool":
            df[col] = df[col].astype(int)

    X = df.drop(columns=["whether you are addicted to phone?"])
    y = df["whether you are addicted to phone?"]
    return X, y


def main():
    X, y = load_clean_dataset()
    print(f"Dataset: {len(X)} records, {X.shape[1]} features, classes={y.value_counts().to_dict()}")

    # Stratified split BEFORE oversampling and scaling to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    maj = train_df[train_df[y.name] == 0]
    min_cls = train_df[train_df[y.name] == 1]
    min_up = resample(min_cls, replace=True, n_samples=len(maj), random_state=42)
    train_bal = pd.concat([maj, min_up])

    X_tr_bal = train_bal.drop(columns=[y.name])
    y_tr_bal = train_bal[y.name]

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_bal)
    X_te_sc = scaler.transform(X_test)

    models = [
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=100, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("GradientBoosting", GradientBoostingClassifier(random_state=42)),
    ]

    print("\n--- Holdout 80/20 Leak-Free Test ---")
    for name, clf in models:
        clf.fit(X_tr_sc, y_tr_bal)
        pred = clf.predict(X_te_sc)
        prob = clf.predict_proba(X_te_sc)[:, 1]
        print(
            f"{name:18s}: Acc={accuracy_score(y_test, pred)*100:.2f}%, "
            f"F1={f1_score(y_test, pred)*100:.2f}%, ROC_AUC={roc_auc_score(y_test, prob):.3f}"
        )

    print("\n--- 5-Fold Stratified CV (No Oversampling) ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, clf in [
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=100, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        accs, f1s = [], []
        for tr_idx, va_idx in skf.split(X, y):
            clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            p = clf.predict(X.iloc[va_idx])
            accs.append(accuracy_score(y.iloc[va_idx], p))
            f1s.append(f1_score(y.iloc[va_idx], p))
        print(
            f"{name:18s}: Mean Acc={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%, "
            f"Mean F1={np.mean(f1s)*100:.2f}%"
        )


if __name__ == "__main__":
    main()
