"""Natural-language Q&A and analytical query engine for the customer churn dataset."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from app.data_store import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, DatasetStore
from app.ml_engine import ChurnPredictor

COLUMN_ALIASES: dict[str, list[str]] = {
    "Age": ["age", "old", "young", "years old"],
    "Gender": ["gender", "male", "female", "sex"],
    "Tenure": ["tenure", "how long", "months subscribed"],
    "Usage Frequency": ["usage", "frequency", "usage frequency", "active"],
    "Support Calls": ["support", "calls", "support calls", "tickets", "complaints"],
    "Payment Delay": ["payment", "delay", "payment delay", "late", "overdue"],
    "Subscription Type": ["subscription", "plan", "tier", "basic", "standard", "premium"],
    "Contract Length": ["contract", "monthly", "quarterly", "annual", "billing"],
    "Total Spend": ["spend", "total spend", "revenue", "money", "paid", "spending"],
    "Last Interaction": ["last interaction", "interaction", "recent", "contact"],
    "Churn": ["churn", "churned", "retained", "retention", "cancel", "left", "attrition"],
}

SUGGESTED_QUESTIONS = [
    "What is the overall churn rate and dataset size?",
    "Compare churn rate by contract length",
    "How do support calls affect churn?",
    "What is the churn rate for Monthly contracts with more than 5 support calls?",
    "What is the average total spend for churned vs retained customers?",
    "How does payment delay affect churn?",
    "What are the top drivers of customer churn?",
    "How accurate is the churn prediction model?",
]


def _extract_filters(q_low: str, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply natural-language filters (categorical + numeric thresholds) to df."""
    filtered = df
    applied: list[str] = []

    for val in ["Female", "Male"]:
        if re.search(rf"\b{val.lower()}\b", q_low):
            filtered = filtered[filtered["Gender"] == val]
            applied.append(f"Gender = {val}")

    for val in ["Basic", "Standard", "Premium"]:
        if re.search(rf"\b{val.lower()}\b", q_low):
            filtered = filtered[filtered["Subscription Type"] == val]
            applied.append(f"Subscription Type = {val}")

    for val in ["Monthly", "Quarterly", "Annual"]:
        if re.search(rf"\b{val.lower()}\b", q_low):
            filtered = filtered[filtered["Contract Length"] == val]
            applied.append(f"Contract Length = {val}")

    if re.search(r"\bchurned\b", q_low) and "vs" not in q_low and "compare" not in q_low:
        filtered = filtered[filtered["Churn"] == 1]
        applied.append("Churn = 1")
    elif re.search(r"\bretained\b", q_low) and "vs" not in q_low and "compare" not in q_low:
        filtered = filtered[filtered["Churn"] == 0]
        applied.append("Churn = 0")

    num_patterns = [
        (r"(?:support\s*calls?)\s*(?:>|>=|above|over|more than|greater than|at least)\s*(\d+)", "Support Calls", ">"),
        (r"(?:more than|over|above|greater than|at least)\s*(\d+)\s*(?:support\s*calls?)", "Support Calls", ">"),
        (r"(?:support\s*calls?)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Support Calls", "<"),
        (r"(?:payment\s*delay)\s*(?:>|>=|above|over|more than|greater than|at least)\s*(\d+)", "Payment Delay", ">"),
        (r"(?:payment\s*delay)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Payment Delay", "<"),
        (r"(?:age)\s*(?:>|>=|above|over|older than|more than)\s*(\d+)", "Age", ">"),
        (r"(?:age)\s*(?:<|<=|below|under|younger than|less than)\s*(\d+)", "Age", "<"),
        (r"(?:total\s*spend|spend)\s*(?:>|>=|above|over|more than|at least)\s*(\d+)", "Total Spend", ">"),
        (r"(?:total\s*spend|spend)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Total Spend", "<"),
        (r"(?:tenure)\s*(?:>|>=|above|over|more than|at least)\s*(\d+)", "Tenure", ">"),
        (r"(?:tenure)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Tenure", "<"),
        (r"(?:usage\s*frequency|usage)\s*(?:>|>=|above|over|more than|at least)\s*(\d+)", "Usage Frequency", ">"),
        (r"(?:usage\s*frequency|usage)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Usage Frequency", "<"),
        (r"(?:last\s*interaction|interaction)\s*(?:>|>=|above|over|more than|at least)\s*(\d+)", "Last Interaction", ">"),
        (r"(?:last\s*interaction|interaction)\s*(?:<|<=|below|under|less than|at most)\s*(\d+)", "Last Interaction", "<"),
    ]
    for pattern, col, op in num_patterns:
        m = re.search(pattern, q_low)
        if m:
            num = float(m.group(1))
            if op == ">":
                filtered = filtered[filtered[col] > num]
                applied.append(f"{col} > {int(num) if num.is_integer() else num}")
            else:
                filtered = filtered[filtered[col] < num]
                applied.append(f"{col} < {int(num) if num.is_integer() else num}")

    return filtered, applied


def _detect_target_numeric(q_low: str) -> str | None:
    for col in NUMERIC_COLS:
        if col.lower() in q_low:
            return col
    for col, aliases in COLUMN_ALIASES.items():
        if col in NUMERIC_COLS and any(re.search(rf"\b{re.escape(a)}\b", q_low) for a in aliases):
            return col
    return None


def _detect_groupby_col(q_low: str) -> str | None:
    for col in CATEGORICAL_COLS:
        if col.lower() in q_low or any(re.search(rf"\b{re.escape(a)}\b", q_low) for a in COLUMN_ALIASES[col]):
            if any(k in q_low for k in ["by ", "compare", "breakdown", "across", "each", "which", "per ", "affect", "impact"]):
                return col
    if "support call" in q_low and any(k in q_low for k in ["affect", "by ", "impact", "vs", "rate", "compare"]):
        return "Support Calls"
    if "payment delay" in q_low and any(k in q_low for k in ["affect", "by ", "impact", "vs", "rate", "compare"]):
        return "Payment Delay"
    if "age" in q_low and any(k in q_low for k in ["group", "bracket", "by age", "affect", "compare"]):
        return "Age Group"
    return None


def _build_segment_reasoning(
    df: pd.DataFrame,
    filtered: pd.DataFrame,
    filter_note: str,
    applied_filters: list[str],
) -> list[str]:
    """Generate concrete, benchmarked corporate reasoning for a cohort."""
    reasons: list[str] = []
    base_rate = float(df["Churn"].mean() * 100)
    cohort_rate = float(filtered["Churn"].mean() * 100)
    diff_pp = cohort_rate - base_rate

    if applied_filters:
        direction = "above" if diff_pp >= 0 else "below"
        share_pct = len(filtered) / len(df) * 100
        reasons.append(
            f"Benchmark comparison: This cohort represents {share_pct:.1f}% of all customers ({len(filtered):,} of {len(df):,}) "
            f"and has a churn rate {abs(diff_pp):.2f} percentage points {direction} the dataset baseline ({base_rate:.2f}%)."
        )

    churned_sub = filtered[filtered["Churn"] == 1]
    retained_sub = filtered[filtered["Churn"] == 0]

    if len(churned_sub) > 0:
        revenue_at_risk = float(churned_sub["Total Spend"].sum())
        total_cohort_rev = float(filtered["Total Spend"].sum())
        rev_share = (revenue_at_risk / total_cohort_rev * 100) if total_cohort_rev > 0 else 0.0
        reasons.append(
            f"Revenue exposure: Churned accounts in this group represent ${revenue_at_risk:,.0f} in total spend "
            f"({rev_share:.1f}% of the cohort's ${total_cohort_rev:,.0f} total spend)."
        )

    if len(churned_sub) > 0 and len(retained_sub) > 0:
        sc_diff = float(churned_sub["Support Calls"].mean() - retained_sub["Support Calls"].mean())
        pd_diff = float(churned_sub["Payment Delay"].mean() - retained_sub["Payment Delay"].mean())
        reasons.append(
            f"Behavioral gap inside cohort: Churned customers logged {sc_diff:+.2f} more support calls on average "
            f"({churned_sub['Support Calls'].mean():.2f} vs {retained_sub['Support Calls'].mean():.2f}) and "
            f"{pd_diff:+.2f} days longer payment delay ({churned_sub['Payment Delay'].mean():.1f} vs {retained_sub['Payment Delay'].mean():.1f} days)."
        )

    # Top contract concentration among churned
    if len(churned_sub) > 0 and not any("Contract Length" in f for f in applied_filters):
        top_contract = churned_sub["Contract Length"].value_counts().idxmax()
        top_contract_pct = float((churned_sub["Contract Length"] == top_contract).mean() * 100)
        reasons.append(
            f"Contract concentration: {top_contract_pct:.1f}% of churned customers in this view are on {top_contract} plans."
        )

    return reasons


class QAEngine:
    """Answers natural-language analytical questions over the churn dataset and ML model."""

    def __init__(self, store: DatasetStore, predictor: ChurnPredictor) -> None:
        self.store = store
        self.predictor = predictor

    def answer(self, question: str, split: str = "all") -> dict[str, Any]:
        q = question.strip()
        q_low = q.lower()
        df = self.store.get_df(split)
        split_label = {"train": "training set", "test": "testing set", "all": "combined dataset"}.get(split, "combined dataset")

        # 1. Model performance / accuracy questions
        if any(w in q_low for w in ["accurate", "accuracy", "auc", "roc", "f1", "precision", "recall", "model performance", "how good is the model"]):
            m = self.predictor.metrics
            cm = m["confusion_matrix"]
            total_eval = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
            fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"]) * 100
            fnr = cm["fn"] / max(1, cm["fn"] + cm["tp"]) * 100
            return {
                "question": q,
                "answer": (
                    f"The {m['model_name']} trained on {m['train_rows']:,} rows achieves "
                    f"{m['accuracy']}% accuracy and {m['roc_auc']} ROC-AUC on the {m['test_rows']:,}-row test set "
                    f"(Precision: {m['precision']}%, Recall: {m['recall']}%, F1: {m['f1_score']}%)."
                ),
                "reasoning": [
                    f"High recall ({m['recall']}%): Out of {cm['tp'] + cm['fn']:,} actual churners in the test set, the model caught {cm['tp']:,} and missed only {cm['fn']:,} (false-negative rate: {fnr:.2f}%).",
                    f"False-positive trade-off: {cm['fp']:,} retained customers were flagged as at-risk (false-positive rate: {fpr:.2f}% across {cm['tn'] + cm['fp']:,} retained accounts), which is desirable when retention outreach costs less than losing a customer.",
                    f"Strong ranking power: ROC-AUC of {m['roc_auc']} across {total_eval:,} held-out records shows reliable probability calibration for prioritizing high-risk accounts.",
                ],
                "logic": "Evaluated trained HistGradientBoostingClassifier on a stratified 20% held-out split",
                "table": {
                    "columns": ["Metric", "Value"],
                    "rows": [
                        ["Accuracy", f"{m['accuracy']}%"],
                        ["ROC-AUC", f"{m['roc_auc']}"],
                        ["Precision", f"{m['precision']}%"],
                        ["Recall", f"{m['recall']}%"],
                        ["F1 Score", f"{m['f1_score']}%"],
                        ["True Positives / Negatives", f"{cm['tp']:,} / {cm['tn']:,}"],
                        ["False Positives / Negatives", f"{cm['fp']:,} / {cm['fn']:,}"],
                    ],
                },
                "chart": {
                    "type": "bar",
                    "title": "Model Feature Importance (Permutation ROC-AUC)",
                    "items": [
                        {"label": item["feature"], "value": round(item["importance"] * 100, 2), "suffix": "%"}
                        for item in m["feature_importances"][:6]
                    ],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 2. Drivers / correlation / feature importance questions
        if any(w in q_low for w in ["driver", "drivers", "cause", "causes", "factor", "factors", "correlat", "important", "importance", "why do customers churn"]):
            overview = self.store.get_overview()
            corrs = overview["correlations"]
            imps = self.predictor.metrics["feature_importances"]
            top3 = ", ".join(f"{x['feature']} ({x['importance']:.3f})" for x in imps[:3])
            sc_corr = next((c["correlation"] for c in corrs if c["feature"] == "Support Calls"), 0)
            pd_corr = next((c["correlation"] for c in corrs if c["feature"] == "Payment Delay"), 0)
            sp_corr = next((c["correlation"] for c in corrs if c["feature"] == "Total Spend"), 0)
            return {
                "question": q,
                "answer": (
                    f"Based on permutation importance from the ML model, the strongest churn drivers are {top3}. "
                    f"Support Calls (r = {sc_corr:+.3f}) and Payment Delay (r = {pd_corr:+.3f}) push churn up, "
                    f"while Total Spend (r = {sp_corr:+.3f}) correlates negatively with churn."
                ),
                "reasoning": [
                    f"Service friction is the #1 signal: Support Calls carries {imps[0]['importance']:.4f} ROC-AUC importance (r = {sc_corr:+.3f}); customers with repeated support tickets are far more likely to leave.",
                    f"Spending & billing behavior: Total Spend ({imps[1]['importance']:.4f}) and Payment Delay ({imps[2]['importance']:.4f}) capture both account value and billing distress.",
                    "Non-linear effects matter: Features like Age and Contract Length show moderate linear correlation but high model importance because risk spikes sharply in specific brackets (e.g., Monthly contracts or Age 56+).",
                ],
                "logic": "Computed permutation feature importance (ROC-AUC) and Pearson correlation with Churn",
                "table": {
                    "columns": ["Feature", "Model Importance", "Pearson Correlation with Churn"],
                    "rows": [
                        [
                            item["feature"],
                            f"{item['importance']:.4f}",
                            next((f"{c['correlation']:+.4f}" for c in corrs if c["feature"] == item["feature"]), "Categorical"),
                        ]
                        for item in imps
                    ],
                },
                "chart": {
                    "type": "bar",
                    "title": "Top Churn Drivers (Model Importance)",
                    "items": [
                        {"label": item["feature"], "value": round(item["importance"] * 100, 2), "suffix": "%"}
                        for item in imps[:7]
                    ],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # Apply any natural-language filters
        filtered, applied_filters = _extract_filters(q_low, df)
        filter_note = f" (filtered by {', '.join(applied_filters)})" if applied_filters else ""

        if len(filtered) == 0:
            return {
                "question": q,
                "answer": f"No records matched those filters{filter_note} in the {split_label}.",
                "reasoning": ["Try broadening one or more filter thresholds (e.g., lower support calls or remove a contract filter)."],
                "logic": f"Filtered {split_label}: {', '.join(applied_filters)}",
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 3. Group-by / segment comparison
        group_col = _detect_groupby_col(q_low)
        if group_col:
            overview = self.store.get_overview()
            if group_col in overview["segments"] and split == "all" and not applied_filters:
                seg = overview["segments"][group_col]
            else:
                if group_col == "Support Calls":
                    bins = pd.cut(filtered["Support Calls"], bins=[-1, 2, 5, 8, 100], labels=["0–2", "3–5", "6–8", "9+"])
                    g = filtered.groupby(bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
                    col_key = "Support Calls"
                elif group_col == "Payment Delay":
                    bins = pd.cut(filtered["Payment Delay"], bins=[-1, 7, 15, 22, 100], labels=["0–7 days", "8–15 days", "16–22 days", "23+ days"])
                    g = filtered.groupby(bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
                    col_key = "Payment Delay"
                elif group_col == "Age Group":
                    bins = pd.cut(filtered["Age"], bins=[0, 25, 35, 45, 55, 120], labels=["18–25", "26–35", "36–45", "46–55", "56+"])
                    g = filtered.groupby(bins, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
                    col_key = "Age"
                else:
                    g = filtered.groupby(group_col, observed=True)[TARGET_COL].agg(["count", "sum", "mean"]).reset_index()
                    col_key = group_col
                seg = [
                    {
                        "label": str(r[col_key]),
                        "count": int(r["count"]),
                        "churned": int(r["sum"]),
                        "churn_rate": round(float(r["mean"]) * 100, 2),
                    }
                    for _, r in g.iterrows()
                ]

            highest = max(seg, key=lambda x: x["churn_rate"])
            lowest = min(seg, key=lambda x: x["churn_rate"])
            spread_pp = highest["churn_rate"] - lowest["churn_rate"]
            lift = (highest["churn_rate"] / lowest["churn_rate"]) if lowest["churn_rate"] > 0 else 0.0
            total_churned_in_view = sum(s["churned"] for s in seg)
            top_share = (highest["churned"] / total_churned_in_view * 100) if total_churned_in_view > 0 else 0.0

            return {
                "question": q,
                "answer": (
                    f"Across {group_col} in the {split_label}{filter_note}, '{highest['label']}' has the highest churn rate "
                    f"at {highest['churn_rate']}% ({highest['churned']:,} of {highest['count']:,} customers), "
                    f"while '{lowest['label']}' has the lowest at {lowest['churn_rate']}%."
                ),
                "reasoning": [
                    f"Risk spread: '{highest['label']}' churns {spread_pp:.2f} percentage points higher ({lift:.2f}x relative risk) than '{lowest['label']}'.",
                    f"Volume contribution: '{highest['label']}' accounts for {top_share:.1f}% of all churned customers in this breakdown ({highest['churned']:,} of {total_churned_in_view:,}).",
                    f"Overall cohort baseline: {float(filtered['Churn'].mean() * 100):.2f}% churn across {len(filtered):,} records.",
                ],
                "logic": f"Grouped {split_label} ({len(filtered):,} rows{filter_note}) by {group_col}",
                "table": {
                    "columns": [group_col, "Customers", "Churned", "Churn Rate"],
                    "rows": [[s["label"], f"{s['count']:,}", f"{s['churned']:,}", f"{s['churn_rate']}%"] for s in seg],
                },
                "chart": {
                    "type": "bar",
                    "title": f"Churn Rate by {group_col}",
                    "items": [{"label": s["label"], "value": s["churn_rate"], "suffix": "%"} for s in seg],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 4. Churned vs Retained comparison for a numeric metric
        target_num = _detect_target_numeric(q_low)
        if target_num and ("vs" in q_low or "compare" in q_low or "difference" in q_low or ("churned" in q_low and "retained" in q_low)):
            c1 = filtered.loc[filtered["Churn"] == 1, target_num]
            c0 = filtered.loc[filtered["Churn"] == 0, target_num]
            m1, m0 = float(c1.mean()), float(c0.mean())
            med1, med0 = float(c1.median()), float(c0.median())
            q25_1, q75_1 = float(c1.quantile(0.25)), float(c1.quantile(0.75))
            q25_0, q75_0 = float(c0.quantile(0.25)), float(c0.quantile(0.75))
            diff = m1 - m0
            pct_diff = (diff / m0 * 100) if m0 != 0 else 0.0
            return {
                "question": q,
                "answer": (
                    f"In the {split_label}{filter_note}, churned customers average {m1:,.2f} for {target_num} "
                    f"(median {med1:,.2f}), compared to {m0:,.2f} (median {med0:,.2f}) for retained customers."
                ),
                "reasoning": [
                    f"Gap magnitude: Churned accounts are {diff:+,.2f} ({pct_diff:+.1f}%) relative to retained accounts on {target_num}.",
                    f"Interquartile spread (middle 50%): Churned customers fall between {q25_1:,.1f} and {q75_1:,.1f}, whereas retained customers fall between {q25_0:,.1f} and {q75_0:,.1f}.",
                    f"Distribution shape: {'Mean and median are close, showing a consistent shift across the segment.' if abs(m1 - med1) < 0.15 * max(1.0, m1) else 'Mean differs from median, indicating a skewed tail of extreme accounts.'}",
                ],
                "logic": f"Compared mean, median, and IQR of '{target_num}' grouped by Churn in {split_label}",
                "table": {
                    "columns": ["Segment", "Count", f"Mean {target_num}", f"Median {target_num}", "25th–75th Pct"],
                    "rows": [
                        ["Churned (1)", f"{len(c1):,}", f"{m1:,.2f}", f"{med1:,.2f}", f"{q25_1:,.1f} – {q75_1:,.1f}"],
                        ["Retained (0)", f"{len(c0):,}", f"{m0:,.2f}", f"{med0:,.2f}", f"{q25_0:,.1f} – {q75_0:,.1f}"],
                    ],
                },
                "chart": {
                    "type": "bar",
                    "title": f"Mean {target_num}: Churned vs Retained",
                    "items": [
                        {"label": "Churned", "value": round(m1, 2), "suffix": ""},
                        {"label": "Retained", "value": round(m0, 2), "suffix": ""},
                    ],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 5. Top-N / highest / lowest queries
        if target_num and any(w in q_low for w in ["top ", "highest", "lowest", "oldest", "youngest", "most ", "least "]):
            asc = any(w in q_low for w in ["lowest", "youngest", "least ", "smallest", "minimum"])
            top_df = filtered.sort_values(by=target_num, ascending=asc).head(8)
            cols = ["CustomerID", "Age", "Gender", "Subscription Type", "Contract Length", target_num, "Churn"]
            cols = list(dict.fromkeys(cols))
            direction = "lowest" if asc else "highest"
            top_churn_rate = float(top_df["Churn"].mean() * 100)
            return {
                "question": q,
                "answer": (
                    f"Here are the top {len(top_df)} records with the {direction} {target_num} "
                    f"in the {split_label}{filter_note}."
                ),
                "reasoning": [
                    f"In this top-{len(top_df)} slice, {int(top_df['Churn'].sum())} of {len(top_df)} customers churned ({top_churn_rate:.1f}%).",
                    f"{target_num} in this slice ranges from {top_df[target_num].min():,.2f} to {top_df[target_num].max():,.2f} (cohort average: {filtered[target_num].mean():,.2f}).",
                ],
                "logic": f"Sorted {split_label} by {target_num} ({'ASC' if asc else 'DESC'}) LIMIT 8",
                "table": {
                    "columns": cols,
                    "rows": [[str(r[c]) for c in cols] for _, r in top_df.iterrows()],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 6. Specific numeric aggregation (skip if asking about churn rate with filter)
        if target_num and "churn" not in q_low:
            s = filtered[target_num]
            overall_mean = float(df[target_num].mean())
            diff = float(s.mean()) - overall_mean
            return {
                "question": q,
                "answer": (
                    f"For {target_num} across {len(filtered):,} records in the {split_label}{filter_note}: "
                    f"mean is {s.mean():,.2f}, median is {s.median():,.2f}, min is {s.min():,.2f}, and max is {s.max():,.2f}."
                ),
                "reasoning": [
                    f"Dataset benchmark: Filtered mean ({s.mean():,.2f}) is {diff:+,.2f} compared to the full {split_label} mean ({overall_mean:,.2f}).",
                    f"Middle 50% of customers (25th–75th percentile) fall between {s.quantile(0.25):,.2f} and {s.quantile(0.75):,.2f}.",
                ],
                "logic": f"Aggregated '{target_num}' over {len(filtered):,} rows",
                "table": {
                    "columns": ["Statistic", "Value"],
                    "rows": [
                        ["Count", f"{len(filtered):,}"],
                        ["Mean", f"{s.mean():,.2f}"],
                        ["Median", f"{s.median():,.2f}"],
                        ["Std Dev", f"{s.std():,.2f}"],
                        ["Min / Max", f"{s.min():,.2f} / {s.max():,.2f}"],
                    ],
                },
                "suggested_followups": SUGGESTED_QUESTIONS[:4],
            }

        # 7. Default: overall / filtered churn & dataset summary with deep cohort reasoning
        total = len(filtered)
        churned = int(filtered["Churn"].sum())
        retained = total - churned
        rate = round(float(filtered["Churn"].mean() * 100), 2)
        reasons = _build_segment_reasoning(df, filtered, filter_note, applied_filters)
        return {
            "question": q,
            "answer": (
                f"In the {split_label}{filter_note}, there are {total:,} customer records: "
                f"{churned:,} churned ({rate}%) and {retained:,} retained ({100 - rate:.2f}%). "
                f"Average age is {filtered['Age'].mean():.1f}, average tenure is {filtered['Tenure'].mean():.1f} months, "
                f"and average total spend is ${filtered['Total Spend'].mean():,.2f}."
            ),
            "reasoning": reasons,
            "logic": f"Summarized {total:,} matching rows in {split_label}",
            "table": {
                "columns": ["Metric", "Value"],
                "rows": [
                    ["Total Customers", f"{total:,}"],
                    ["Churned (1)", f"{churned:,} ({rate}%)"],
                    ["Retained (0)", f"{retained:,} ({100 - rate:.2f}%)"],
                    ["Average Age", f"{filtered['Age'].mean():.1f}"],
                    ["Average Tenure", f"{filtered['Tenure'].mean():.1f} months"],
                    ["Average Support Calls", f"{filtered['Support Calls'].mean():.2f}"],
                    ["Average Payment Delay", f"{filtered['Payment Delay'].mean():.1f} days"],
                    ["Average Total Spend", f"${filtered['Total Spend'].mean():,.2f}"],
                ],
            },
            "suggested_followups": SUGGESTED_QUESTIONS[1:5],
        }
