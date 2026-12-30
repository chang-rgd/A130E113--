"""
信用卡交易異常偵測 — FastAPI REST API 服務
使用經典輕量的 FastAPI 框架，並啟用 CORS 以便前端靜態網站跨來源呼叫。
專案名稱：A130E113_CreditCardAnomalyDetection_20261230_AGY
啟動指令：uvicorn app_fastapi:app --host 127.0.0.1 --port 8000
文件網址：http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# 設定路徑並於模組載入時預先讀取模型、Scaler 與實驗數據（避免每次請求重複讀檔）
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

# 初始化 FastAPI 應用程式
app = FastAPI(
    title="Credit Card Anomaly Detection API",
    description="A130E113 信用卡交易異常偵測 REST API（30 模型 + PCA/t-SNE/UMAP）",
    version="1.0.0",
)

# 允許跨來源請求（CORS），讓部署在 GitHub Pages / Firebase / Cloudflare 的靜態前端能呼叫本 API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionRequest(BaseModel):
    """單筆交易預測的請求資料結構（透過 Pydantic 自動驗證型態與範圍）。"""
    features: Dict[str, float] = Field(..., description="包含 Time, V1~V28, Amount 的字典")
    threshold: float = Field(0.5, ge=0.01, le=0.99, description="判定為盜刷的機率門檻")


class BatchTransactionRequest(BaseModel):
    """批次交易預測的請求資料結構。"""
    transactions: List[Dict[str, float]]
    threshold: float = Field(0.5, ge=0.01, le=0.99)


@app.get("/")
def root():
    """根路徑：回傳專案基本資訊與最佳模型摘要。"""
    return {
        "project": META["project"],
        "student_id": META["student_id"],
        "best_model": META["best_model"]["algorithm"],
        "best_sampling": META["best_model"]["sampling"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """健康檢查端點：供監控或前端確認 API 與模型是否正常運作。"""
    return {"status": "ok", "model_loaded": True, "n_features": len(FEATURE_COLS)}


@app.get("/meta")
def meta():
    """回傳完整模型中繼資料（特徵清單、資料集統計、最佳模型指標）。"""
    return META


@app.get("/models")
def list_models(sampling: str | None = Query(None, description="Original / SMOTE / ADASYN")):
    """查詢第一階段 30 種模型結果；可透過查詢參數 sampling 篩選特定策略。"""
    if sampling:
        return [r for r in RESULTS_30 if r["sampling"].lower() == sampling.lower()]
    return RESULTS_30


@app.get("/dr_results")
def dr_results():
    """查詢第二階段 PCA / t-SNE / UMAP 進階降維實驗結果。"""
    return RESULTS_DR


@app.get("/samples")
def get_samples():
    """回傳測試集真實交易樣本（5 筆盜刷 + 5 筆正常），供前端快速測試預測。"""
    return SAMPLES


def _score_row(feat_dict: Dict[str, float], threshold: float) -> dict:
    """內部共用推論函式：檢查欄位 → 標準化 → 模型推論機率 → 依門檻分類。"""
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
    """單筆交易即時異常偵測預測端點。"""
    return _score_row(req.features, req.threshold)


@app.post("/predict_batch")
def predict_batch(req: BatchTransactionRequest):
    """批次交易異常偵測預測端點（單次上限 1,000 筆以保護伺服器資源）。"""
    if not req.transactions:
        raise HTTPException(status_code=400, detail="transactions 不可為空")
    if len(req.transactions) > 1000:
        raise HTTPException(status_code=400, detail="單次批次上限為 1000 筆")
    results = [_score_row(t, req.threshold) for t in req.transactions]
    n_fraud = sum(r["prediction"] for r in results)
    return {"count": len(results), "fraud_detected": n_fraud, "results": results}
