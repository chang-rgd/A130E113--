"""
FastAPI REST API Service for Credit Card Anomaly Detection
Classic, lightweight FastAPI service with CORS enabled.
Project: A130E113_CreditCardAnomalyDetection_20261230_AGY
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

META = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
FEATURE_COLS: List[str] = META["feature_cols"]
BEST_MODEL = joblib.load(MODELS_DIR / "best_model.joblib")
SCALER = joblib.load(MODELS_DIR / "scaler.joblib")
RESULTS_30 = json.loads((OUT_DIR / "results_30_models.json").read_text(encoding="utf-8"))
RESULTS_DR = json.loads((OUT_DIR / "results_dr_combined.json").read_text(encoding="utf-8"))
SAMPLES = json.loads((OUT_DIR / "sample_transactions.json").read_text(encoding="utf-8"))

app = FastAPI(
    title="Credit Card Anomaly Detection API",
    description="A130E113 信用卡交易異常偵測 REST API（30 模型 + PCA/t-SNE/UMAP）",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="包含 Time, V1~V28, Amount 的字典")
    threshold: float = Field(0.5, ge=0.01, le=0.99, description="判定為盜刷的機率門檻")


class BatchTransactionRequest(BaseModel):
    transactions: List[Dict[str, float]]
    threshold: float = Field(0.5, ge=0.01, le=0.99)


@app.get("/")
def root():
    return {
        "project": META["project"],
        "student_id": META["student_id"],
        "best_model": META["best_model"]["algorithm"],
        "best_sampling": META["best_model"]["sampling"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "n_features": len(FEATURE_COLS)}


@app.get("/meta")
def meta():
    return META


@app.get("/models")
def list_models(sampling: str | None = Query(None, description="Original / SMOTE / ADASYN")):
    if sampling:
        return [r for r in RESULTS_30 if r["sampling"].lower() == sampling.lower()]
    return RESULTS_30


@app.get("/dr_results")
def dr_results():
    return RESULTS_DR


@app.get("/samples")
def get_samples():
    return SAMPLES


def _score_row(feat_dict: Dict[str, float], threshold: float) -> dict:
    missing = [c for c in FEATURE_COLS if c not in feat_dict]
    if missing:
        raise HTTPException(status_code=400, detail=f"缺少特徵欄位: {missing}")
    x = np.array([[float(feat_dict[c]) for c in FEATURE_COLS]], dtype=np.float32)
    x_scaled = SCALER.transform(x)
    prob = float(BEST_MODEL.predict_proba(x_scaled)[0, 1])
    pred = int(prob >= threshold)
    return {
        "prediction": pred,
        "label": "fraud" if pred == 1 else "normal",
        "fraud_probability": round(prob, 6),
        "threshold": threshold,
        "model": f"{META['best_model']['algorithm']} ({META['best_model']['sampling']})",
    }


@app.post("/predict")
def predict(req: TransactionRequest):
    return _score_row(req.features, req.threshold)


@app.post("/predict_batch")
def predict_batch(req: BatchTransactionRequest):
    if not req.transactions:
        raise HTTPException(status_code=400, detail="transactions 不可為空")
    if len(req.transactions) > 1000:
        raise HTTPException(status_code=400, detail="單次批次上限為 1000 筆")
    results = [_score_row(t, req.threshold) for t in req.transactions]
    n_fraud = sum(r["prediction"] for r in results)
    return {"count": len(results), "fraud_detected": n_fraud, "results": results}
