"""Dataset loading, caching, summary analytics, and exploration queries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
TRAIN_FILE = DATASET_DIR / "customer_churn_dataset-training-master.csv"
TEST_FILE = DATASET_DIR / "customer_churn_dataset-testing-master.csv"

NUMERIC_COLS = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
]
CATEGORICAL_COLS = ["Gender", "Subscription Type", "Contract Length"]
TARGET_COL = "Churn"
ALL_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def _load_clean_csv(path: Path, split_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna().copy()
    int_cols = ["CustomerID", "Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay", "Last Interaction", "Churn"]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
    df["Total Spend"] = df["Total Spend"].astype(float)
    df["Split"] = split_name
    return df


class DatasetStore:
    """In-memory store for training, testing, and combined customer churn data."""

    def __init__(self) -> None:
        self.train_df = _load_clean_csv(TRAIN_FILE, "train")
        self.test_df = _load_clean_csv(TEST_FILE, "test")
        self.all_df = pd.concat([self.train_df, self.test_df], ignore_index=True)
        self._overview_cache: dict[str, Any] | None = None

    def get_df(self, split: str = "all") -> pd.DataFrame:
        if split == "train":
            return self.train_df
        if split == "test":
            return self.test_df
        return self.all_df

    def get_overview(self) -> dict[str, Any]:
        if self._overview_cache is not None:
            return self._overview_cache

        df = self.all_df
        total_rows = int(len(df))
        churn_rate = float(df[TARGET_COL].mean() * 100)

        numeric_summary = []
        for col in NUMERIC_COLS:
            s = df[col]
            churned_mean = float(df.loc[df[TARGET_COL] == 1, col].mean())
            retained_mean = float(df.loc[df[TARGET_COL] == 0, col].mean())
            numeric_summary.append(
                {
                    "column": col,
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                    "mean": round(float(s.mean()), 2),
                    "median": round(float(s.median()), 2),
                    "std": round(float(s.std()), 2),
                    "churned_mean": round(churned_mean, 2),
                    "retained_mean": round(retained_mean, 2),
                }
            )

        segments: dict[str, list[dict[str, Any]]] = {}
        for col in CATEGORICAL_COLS:
            grouped = (
                df.groupby(col, observed=True)[TARGET_COL]
                .agg(["count", "sum", "mean"])
                .reset_index()
            )
            segments[col] = [
                {
                    "label": str(row[col]),
                    "count": int(row["count"]),
                    "churned": int(row["sum"]),
                    "churn_rate": round(float(row["mean"]) * 100, 2),
                }
                for _, row in grouped.iterrows()
            ]

        # Bucketed Support Calls (0-2, 3-5, 6-8, 9+)
        sc_bins = pd.cut(df["Support Calls"], bins=[-1, 2, 5, 8, 100], labels=["0–2", "3–5", "6–8", "9+"])
        sc_grouped = df.groupby(sc_bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
        segments["Support Calls"] = [
            {
                "label": str(row["Support Calls"]),
                "count": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": round(float(row["mean"]) * 100, 2),
            }
            for _, row in sc_grouped.iterrows()
        ]

        # Bucketed Payment Delay (0-7, 8-15, 16-22, 23+)
        pd_bins = pd.cut(df["Payment Delay"], bins=[-1, 7, 15, 22, 100], labels=["0–7 days", "8–15 days", "16–22 days", "23+ days"])
        pd_grouped = df.groupby(pd_bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
        segments["Payment Delay"] = [
            {
                "label": str(row["Payment Delay"]),
                "count": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": round(float(row["mean"]) * 100, 2),
            }
            for _, row in pd_grouped.iterrows()
        ]

        # Age groups
        age_bins = pd.cut(df["Age"], bins=[0, 25, 35, 45, 55, 120], labels=["18–25", "26–35", "36–45", "46–55", "56+"])
        age_grouped = df.groupby(age_bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
        segments["Age Group"] = [
            {
                "label": str(row["Age"]),
                "count": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": round(float(row["mean"]) * 100, 2),
            }
            for _, row in age_grouped.iterrows()
        ]

        # Correlations with Churn
        corr_series = df[NUMERIC_COLS + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)
        correlations = [
            {"feature": col, "correlation": round(float(val), 4)}
            for col, val in corr_series.sort_values(key=np.abs, ascending=False).items()
        ]

        self._overview_cache = {
            "files": [
                {
                    "name": TRAIN_FILE.name,
                    "split": "train",
                    "rows": int(len(self.train_df)),
                    "churn_rate": round(float(self.train_df[TARGET_COL].mean() * 100), 2),
                },
                {
                    "name": TEST_FILE.name,
                    "split": "test",
                    "rows": int(len(self.test_df)),
                    "churn_rate": round(float(self.test_df[TARGET_COL].mean() * 100), 2),
                },
            ],
            "total_rows": total_rows,
            "churned_count": int(df[TARGET_COL].sum()),
            "retained_count": int((df[TARGET_COL] == 0).sum()),
            "overall_churn_rate": round(churn_rate, 2),
            "avg_total_spend": round(float(df["Total Spend"].mean()), 2),
            "avg_tenure": round(float(df["Tenure"].mean()), 2),
            "avg_support_calls": round(float(df["Support Calls"].mean()), 2),
            "numeric_summary": numeric_summary,
            "segments": segments,
            "correlations": correlations,
            "categorical_options": {
                col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLS
            },
        }
        return self._overview_cache

    def explore(
        self,
        split: str = "all",
        churn: str | None = None,
        gender: str | None = None,
        subscription_type: str | None = None,
        contract_length: str | None = None,
        min_age: int | None = None,
        max_age: int | None = None,
        search: str | None = None,
        sort_by: str = "CustomerID",
        sort_dir: str = "asc",
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        df = self.get_df(split)
        mask = pd.Series(True, index=df.index)

        if churn in ("0", "1"):
            mask &= df["Churn"] == int(churn)
        if gender:
            mask &= df["Gender"] == gender
        if subscription_type:
            mask &= df["Subscription Type"] == subscription_type
        if contract_length:
            mask &= df["Contract Length"] == contract_length
        if min_age is not None:
            mask &= df["Age"] >= min_age
        if max_age is not None:
            mask &= df["Age"] <= max_age
        if search and search.strip():
            q = search.strip()
            if q.isdigit():
                mask &= df["CustomerID"].astype(str).str.contains(q, regex=False)
            else:
                q_low = q.lower()
                mask &= (
                    df["Gender"].str.lower().str.contains(q_low, regex=False)
                    | df["Subscription Type"].str.lower().str.contains(q_low, regex=False)
                    | df["Contract Length"].str.lower().str.contains(q_low, regex=False)
                )

        filtered = df.loc[mask]
        total_matches = int(len(filtered))

        valid_sort_cols = set(df.columns)
        if sort_by not in valid_sort_cols:
            sort_by = "CustomerID"
        ascending = sort_dir.lower() != "desc"

        page_size = max(5, min(100, page_size))
        total_pages = max(1, (total_matches + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        end = start + page_size

        sorted_slice = filtered.sort_values(by=sort_by, ascending=ascending, kind="mergesort").iloc[start:end]
        rows = sorted_slice.to_dict(orient="records")

        return {
            "total_matches": total_matches,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "filtered_churn_rate": round(float(filtered["Churn"].mean() * 100), 2) if total_matches > 0 else 0.0,
            "rows": rows,
        }

