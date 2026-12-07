"""FastAPI application serving the Customer Churn Analytics & Prediction platform."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.data_store import DatasetStore
from app.ml_engine import ChurnPredictor
from app.qa_engine import SUGGESTED_QUESTIONS, QAEngine

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="Customer Churn Analytics & Prediction",
    description="Interactive data Q&A, dataset exploration, and ML churn prediction.",
    version="1.0.0",
)

store = DatasetStore()
predictor = ChurnPredictor(store)
qa_engine = QAEngine(store, predictor)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    split: Literal["all", "train", "test"] = "all"


class PredictRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    gender: Literal["Female", "Male"]
    tenure: int = Field(..., ge=0, le=120)
    usage_frequency: int = Field(..., ge=0, le=100)
    support_calls: int = Field(..., ge=0, le=50)
    payment_delay: int = Field(..., ge=0, le=90)
    subscription_type: Literal["Basic", "Standard", "Premium"]
    contract_length: Literal["Monthly", "Quarterly", "Annual"]
    total_spend: float = Field(..., ge=0, le=100000)
    last_interaction: int = Field(..., ge=0, le=120)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview() -> dict:
    return {
        "dataset": store.get_overview(),
        "model": predictor.metrics,
        "suggested_questions": SUGGESTED_QUESTIONS,
    }


@app.get("/api/explore")
def explore_data(
    split: Literal["all", "train", "test"] = "all",
    churn: str | None = Query(default=None),
    gender: str | None = Query(default=None),
    subscription_type: str | None = Query(default=None),
    contract_length: str | None = Query(default=None),
    min_age: int | None = Query(default=None, ge=0, le=120),
    max_age: int | None = Query(default=None, ge=0, le=120),
    search: str | None = Query(default=None, max_length=100),
    sort_by: str = Query(default="CustomerID"),
    sort_dir: Literal["asc", "desc"] = "asc",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
) -> dict:
    return store.explore(
        split=split,
        churn=churn,
        gender=gender,
        subscription_type=subscription_type,
        contract_length=contract_length,
        min_age=min_age,
        max_age=max_age,
        search=search,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return qa_engine.answer(req.question, split=req.split)


@app.post("/api/predict")
def predict_churn(req: PredictRequest) -> dict:
    return predictor.predict(req.model_dump())


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

