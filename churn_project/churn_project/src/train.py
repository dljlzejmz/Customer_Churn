"""
train.py
--------
Full modeling pipeline for the customer churn classification project:

1. Load the cleaned data (falls back to running the clean step if needed)
2. Feature engineering (new features + preprocessing pipeline)
3. Train/test split
4. Train 3 models: LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
5. 5-fold stratified cross-validation for each model (F1, ROC-AUC)
6. Evaluate all 3 on the held-out test set, print a comparison table
7. Save: comparison table (CSV), ROC curve plot, confusion matrices, and the
   best model (joblib) to outputs/

Run:
    python src/train.py
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from eda import load_and_clean

RANDOM_STATE = 42
OUT_DIR = "outputs"


# --------------------------------------------------------------------------
# 1. Feature engineering
# --------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure buckets: captures non-linear "new customer risk" that a linear
    # model couldn't otherwise see from raw tenure alone.
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49-72mo"],
    )

    # Average monthly spend so far (robust to tenure=0 edge case).
    df["avg_monthly_spend"] = df["total_charges"] / df["tenure"].clip(lower=1)

    # Count of "sticky" add-on services the customer has opted into.
    addon_cols = ["online_security", "tech_support", "streaming_tv"]
    df["num_addon_services"] = (df[addon_cols] == "Yes").sum(axis=1)

    # Interaction: month-to-month customers paying high bills are the
    # highest-risk segment in telecom churn in practice.
    df["is_month_to_month"] = (df["contract_type"] == "Month-to-month").astype(int)
    df["high_bill_flag"] = (df["monthly_charges"] > df["monthly_charges"].median()).astype(int)

    return df


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_features),
        ]
    )


# --------------------------------------------------------------------------
# 2. Model zoo
# --------------------------------------------------------------------------
def get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def main():
    os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

    # --- Load + engineer ---
    df = load_and_clean()
    df = engineer_features(df)

    target = "churn_flag"
    drop_cols = ["customer_id", "churn", target]
    X = df.drop(columns=drop_cols)
    y = df[target]

    categorical_features = X.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    fitted_pipelines = {}

    plt.figure(figsize=(7, 6))
    ax = plt.gca()

    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

        # --- Cross-validation on the TRAINING set only (no leakage) ---
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=-1,
        )

        # --- Fit on full training set, evaluate on held-out test set ---
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        test_f1 = f1_score(y_test, y_pred)
        test_auc = roc_auc_score(y_test, y_proba)

        results.append({
            "model": name,
            "cv_f1_mean": cv_scores["test_f1"].mean(),
            "cv_f1_std": cv_scores["test_f1"].std(),
            "cv_roc_auc_mean": cv_scores["test_roc_auc"].mean(),
            "cv_roc_auc_std": cv_scores["test_roc_auc"].std(),
            "test_f1": test_f1,
            "test_roc_auc": test_auc,
        })

        fitted_pipelines[name] = pipe

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, target_names=["No churn", "Churn"]))

        # Confusion matrix
        fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax_cm
        )
        ax_cm.set_title(f"Confusion Matrix - {name}")
        fig_cm.tight_layout()
        fig_cm.savefig(f"{OUT_DIR}/figures/confusion_{name}.png", dpi=150)
        plt.close(fig_cm)

        # Add to the shared ROC plot
        RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("ROC Curve Comparison (test set)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/figures/roc_comparison.png", dpi=150)
    plt.close()

    # --- Comparison table ---
    results_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False)
    results_df.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
    print("\n================ MODEL COMPARISON ================")
    print(results_df.to_string(index=False))

    # --- Save the best model (by test ROC-AUC) ---
    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted_pipelines[best_name]
    joblib.dump(best_pipe, f"{OUT_DIR}/best_model_{best_name}.joblib")
    print(f"\nBest model: {best_name} -> saved to {OUT_DIR}/best_model_{best_name}.joblib")

    # --- Feature importance for the best tree-based model (if applicable) ---
    if best_name in ("DecisionTree", "RandomForest"):
        feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
        importances = best_pipe.named_steps["model"].feature_importances_
        imp_df = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)

        plt.figure(figsize=(7, 6))
        imp_df.sort_values().plot(kind="barh", color="teal")
        plt.title(f"Top 15 Feature Importances - {best_name}")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/figures/feature_importance_{best_name}.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
