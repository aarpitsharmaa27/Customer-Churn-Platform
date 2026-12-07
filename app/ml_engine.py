"""Machine Learning churn prediction engine using scikit-learn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from app.data_store import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, DatasetStore

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


class ChurnPredictor:
    """Trains, caches, evaluates, and serves the customer churn ML model."""

    def __init__(self, store: DatasetStore) -> None:
        self.store = store
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self._load_or_train()

    def _load_or_train(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.pipeline = bundle["pipeline"]
            self.metrics = bundle["metrics"]
            return
        self.train_and_evaluate()

    def train_and_evaluate(self) -> dict[str, Any]:
        all_df = self.store.all_df
        train_df, test_df = train_test_split(
            all_df, test_size=0.2, random_state=42, stratify=all_df[TARGET_COL]
        )

        X_train = train_df[FEATURE_COLS]
        y_train = train_df[TARGET_COL]
        X_test = test_df[FEATURE_COLS]
        y_test = test_df[TARGET_COL]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", NUMERIC_COLS),
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    CATEGORICAL_COLS,
                ),
            ]
        )

        clf = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            learning_rate=0.08,
            categorical_features=[len(NUMERIC_COLS) + i for i in range(len(CATEGORICAL_COLS))],
            random_state=42,
        )

        pipeline = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        # Permutation importance on a 10k stratified sample for fast startup
        sample_df = test_df.sample(n=min(10000, len(test_df)), random_state=42)
        perm = permutation_importance(
            pipeline,
            sample_df[FEATURE_COLS],
            sample_df[TARGET_COL],
            n_repeats=3,
            random_state=42,
            scoring="roc_auc",
        )
        importances = [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in sorted(
                zip(FEATURE_COLS, perm.importances_mean),
                key=lambda x: x[1],
                reverse=True,
            )
        ]

        metrics = {
            "model_name": "HistGradientBoostingClassifier",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "precision": round(float(precision_score(y_test, y_pred)) * 100, 2),
            "recall": round(float(recall_score(y_test, y_pred)) * 100, 2),
            "f1_score": round(float(f1_score(y_test, y_pred)) * 100, 2),
            "confusion_matrix": {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            },
            "feature_importances": importances,
        }

        self.pipeline = pipeline
        self.metrics = metrics
        joblib.dump({"pipeline": pipeline, "metrics": metrics}, MODEL_PATH)
        return metrics

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.pipeline is not None
        row = {
            "Age": int(payload["age"]),
            "Gender": str(payload["gender"]),
            "Tenure": int(payload["tenure"]),
            "Usage Frequency": int(payload["usage_frequency"]),
            "Support Calls": int(payload["support_calls"]),
            "Payment Delay": int(payload["payment_delay"]),
            "Subscription Type": str(payload["subscription_type"]),
            "Contract Length": str(payload["contract_length"]),
            "Total Spend": float(payload["total_spend"]),
            "Last Interaction": int(payload["last_interaction"]),
        }
        input_df = pd.DataFrame([row])
        prob = float(self.pipeline.predict_proba(input_df)[0, 1])
        prob_pct = round(prob * 100, 2)
        predicted_churn = 1 if prob >= 0.5 else 0

        if prob_pct >= 65:
            risk_level = "High"
        elif prob_pct >= 35:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        factors = self._explain_factors(row)
        recommendations = self._build_recommendations(row, risk_level)

        return {
            "churn_probability": prob_pct,
            "retain_probability": round(100.0 - prob_pct, 2),
            "predicted_churn": predicted_churn,
            "prediction_label": "Likely to Churn" if predicted_churn == 1 else "Likely to Retain",
            "risk_level": risk_level,
            "key_risk_factors": factors,
            "recommendations": recommendations,
            "input_summary": row,
        }

    def _explain_factors(self, row: dict[str, Any]) -> list[dict[str, str]]:
        df = self.store.all_df
        base_churn = float(df["Churn"].mean() * 100)
        factors: list[dict[str, str]] = []

        avg_calls = float(df["Support Calls"].mean())
        calls_cohort_rate = float(df.loc[df["Support Calls"] >= 5, "Churn"].mean() * 100)
        low_calls_rate = float(df.loc[df["Support Calls"] <= 2, "Churn"].mean() * 100)
        if row["Support Calls"] >= 5:
            factors.append(
                {
                    "factor": "Support Calls",
                    "impact": "high_risk",
                    "detail": (
                        f"{row['Support Calls']} calls exceeds the dataset average ({avg_calls:.1f}). "
                        f"Accounts with 5+ support calls churn at {calls_cohort_rate:.1f}% vs {base_churn:.1f}% baseline."
                    ),
                }
            )
        elif row["Support Calls"] <= 2:
            factors.append(
                {
                    "factor": "Support Calls",
                    "impact": "protective",
                    "detail": (
                        f"{row['Support Calls']} calls is low (avg {avg_calls:.1f}); "
                        f"customers with 0–2 calls churn at {low_calls_rate:.1f}% vs {base_churn:.1f}% baseline."
                    ),
                }
            )

        contract_rate = float(df.loc[df["Contract Length"] == row["Contract Length"], "Churn"].mean() * 100)
        if row["Contract Length"] == "Monthly":
            factors.append(
                {
                    "factor": "Contract Length",
                    "impact": "high_risk",
                    "detail": f"Monthly contracts carry a {contract_rate:.1f}% historical churn rate ({contract_rate - base_churn:+.1f} pp vs baseline).",
                }
            )
        else:
            factors.append(
                {
                    "factor": "Contract Length",
                    "impact": "protective",
                    "detail": f"{row['Contract Length']} plans show a {contract_rate:.1f}% churn rate, substantially lower than Monthly plans.",
                }
            )

        avg_delay = float(df["Payment Delay"].mean())
        high_delay_rate = float(df.loc[df["Payment Delay"] >= 15, "Churn"].mean() * 100)
        low_delay_rate = float(df.loc[df["Payment Delay"] <= 7, "Churn"].mean() * 100)
        if row["Payment Delay"] >= 15:
            factors.append(
                {
                    "factor": "Payment Delay",
                    "impact": "high_risk",
                    "detail": (
                        f"{row['Payment Delay']} days delay exceeds the {avg_delay:.1f}-day average; "
                        f"accounts delayed 15+ days churn at {high_delay_rate:.1f}%."
                    ),
                }
            )
        elif row["Payment Delay"] <= 7:
            factors.append(
                {
                    "factor": "Payment Delay",
                    "impact": "protective",
                    "detail": f"{row['Payment Delay']} days delay is well below average ({avg_delay:.1f} days); 0–7 day accounts churn at {low_delay_rate:.1f}%.",
                }
            )

        avg_spend = float(df["Total Spend"].mean())
        if row["Total Spend"] < 500:
            low_spend_rate = float(df.loc[df["Total Spend"] < 500, "Churn"].mean() * 100)
            factors.append(
                {
                    "factor": "Total Spend",
                    "impact": "moderate_risk",
                    "detail": f"${row['Total Spend']:.0f} spend is below the ${avg_spend:.0f} average (under-$500 accounts churn at {low_spend_rate:.1f}%).",
                }
            )
        elif row["Total Spend"] >= 700:
            high_spend_rate = float(df.loc[df["Total Spend"] >= 700, "Churn"].mean() * 100)
            factors.append(
                {
                    "factor": "Total Spend",
                    "impact": "protective",
                    "detail": f"${row['Total Spend']:.0f} spend exceeds the ${avg_spend:.0f} average ($700+ accounts churn at {high_spend_rate:.1f}%).",
                }
            )

        if row["Age"] >= 50:
            age_rate = float(df.loc[df["Age"] >= 50, "Churn"].mean() * 100)
            factors.append(
                {
                    "factor": "Age",
                    "impact": "moderate_risk",
                    "detail": f"Age {row['Age']} falls in the 50+ bracket, which has a {age_rate:.1f}% churn rate vs {base_churn:.1f}% baseline.",
                }
            )

        return factors[:5]

    def _build_recommendations(self, row: dict[str, Any], risk_level: str) -> list[str]:
        recs: list[str] = []
        if row["Support Calls"] >= 4:
            recs.append("Prioritize proactive account-manager outreach to resolve open support issues.")
        if row["Contract Length"] == "Monthly":
            recs.append("Offer an incentive (e.g., 15% discount) to migrate from Monthly to Annual billing.")
        if row["Payment Delay"] >= 12:
            recs.append("Enable automated payment reminders or flexible billing grace periods.")
        if row["Usage Frequency"] <= 10:
            recs.append("Trigger an onboarding/engagement campaign highlighting underused features.")
        if not recs:
            if risk_level == "Low":
                recs.append("Customer profile is healthy; maintain regular check-ins and loyalty perks.")
            else:
                recs.append("Monitor engagement metrics and offer a tailored renewal check-in.")
        return recs
