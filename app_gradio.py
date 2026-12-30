"""
信用卡交易異常偵測 — Gradio 互動網站
使用經典輕量的 gr.Blocks 介面（不引入額外複雜前端框架）。
專案名稱：A130E113_CreditCardAnomalyDetection_20261230_AGY
啟動指令：python app_gradio.py（預設網址 http://127.0.0.1:7860）
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

# 設定專案相關資料夾路徑
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
CHARTS_DIR = OUT_DIR / "charts"

# 啟動時一次性載入模型中繼資料、最佳模型、標準化器（Scaler）、樣本與實驗結果表
META = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
FEATURE_COLS = META["feature_cols"]                          # 模型輸入特徵名稱順序 (Time, V1~V28, Amount)
BEST_MODEL = joblib.load(MODELS_DIR / "best_model.joblib")   # 第一階段最佳模型 (ExtraTrees / Original)
SCALER = joblib.load(MODELS_DIR / "scaler.joblib")           # 僅於訓練集 fit 的 StandardScaler
SAMPLES = json.loads((OUT_DIR / "sample_transactions.json").read_text(encoding="utf-8"))
DF_30 = pd.read_csv(OUT_DIR / "results_30_models.csv")       # 30 模型實驗指標
DF_DR_SUB = pd.read_csv(OUT_DIR / "results_dr_subset.csv")   # 子集 20,000 筆降維結果
DF_DR_PCA = pd.read_csv(OUT_DIR / "results_dr_full_pca.csv") # 全量資料集 PCA 結果


def predict_single(json_text: str, threshold: float):
    """根據輸入的交易 JSON 特徵與判定門檻，輸出是否疑似盜刷、機率與詳細資訊。"""
    try:
        payload = json.loads(json_text)
        # 檢查是否缺少必要特徵欄位
        missing = [c for c in FEATURE_COLS if c not in payload]
        if missing:
            return f"錯誤：缺少特徵欄位：{', '.join(missing[:8])}", 0.0, ""
        # 依訓練時的欄位順序組成二維陣列，並套用相同的 StandardScaler 進行標準化
        arr = np.array([[float(payload[c]) for c in FEATURE_COLS]], dtype=np.float32)
        arr_scaled = SCALER.transform(arr)
        # 取得預測為盜刷類別（Class=1）的機率
        prob = float(BEST_MODEL.predict_proba(arr_scaled)[0, 1])
        label = "⚠️ 疑似盜刷 (Class=1)" if prob >= threshold else "✅ 正常交易 (Class=0)"
        detail = (
            f"使用模型：{META['best_model']['algorithm']} ({META['best_model']['sampling']})\n"
            f"判定門檻：{threshold:.2f}\n"
            f"盜刷機率：{prob:.6f} ({prob*100:.2f}%)\n"
            f"交易金額：${float(payload.get('Amount', 0)):.2f}"
        )
        return label, round(prob, 6), detail
    except Exception as e:
        return f"輸入格式錯誤：{e}", 0.0, ""


def load_sample(idx_label: str):
    """從下拉選單選擇的測試集真實樣本載入特徵 JSON，並回傳其真實標籤供對照。"""
    idx = int(idx_label.split(":")[0].replace("樣本", "").strip()) - 1
    s = dict(SAMPLES[idx])
    true_label = s.pop("label_name", "")
    s.pop("true_class", None)  # 移除標籤欄位避免誤當成輸入特徵
    return json.dumps(s, indent=2), f"已載入真實標籤：{true_label}"


def filter_30(strategy: str):
    """依選擇的採樣策略（全部 / Original / SMOTE / ADASYN）篩選 30 模型排行榜。"""
    if strategy == "全部 (30)":
        d = DF_30.copy()
    else:
        d = DF_30[DF_30["sampling"] == strategy].copy()
    cols = ["algorithm", "algorithm_zh", "category", "sampling", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_sec"]
    return d[cols].round(4)


def build_app() -> gr.Blocks:
    """建構包含 4 個分頁的 Gradio 互動介面。"""
    sample_choices = [
        f"樣本 {i+1}: {s['label_name']} | 金額=${s['Amount']:.2f}"
        for i, s in enumerate(SAMPLES)
    ]
    best = META["best_model"]
    ds = META["dataset"]

    with gr.Blocks(title="A130E113 信用卡交易異常偵測系統") as demo:
        # 頂部專案標題與最佳模型摘要
        gr.Markdown(
            f"""
            # 信用卡交易異常偵測系統（A130E113_CreditCardAnomalyDetection_20261230_AGY）
            **資料集**：`creditcard.csv`（{ds['n_rows']:,} 筆交易、{ds['n_fraud']:,} 筆盜刷，盜刷率 `{ds['fraud_rate']:.4f}%`） ｜
            **最佳模型**：`{best['algorithm']} ({best['sampling']})`（F1=`{best['f1']:.4f}`、PR-AUC=`{best['pr_auc']:.4f}`、ROC-AUC=`{best['roc_auc']:.4f}`）
            """
        )

        # 分頁 1：即時單筆交易異常偵測
        with gr.Tab("即時異常偵測"):
            with gr.Row():
                with gr.Column(scale=1):
                    sample_dd = gr.Dropdown(
                        choices=sample_choices,
                        value=sample_choices[0],
                        label="選擇測試集真實樣本",
                    )
                    load_btn = gr.Button("載入樣本 JSON")
                    sample_hint = gr.Textbox(label="樣本說明", interactive=False)
                    # 可動態調整判定門檻以觀察 Precision / Recall 取捨
                    threshold_sl = gr.Slider(0.05, 0.95, value=0.50, step=0.01, label="盜刷判定門檻 (Threshold)")
                    predict_btn = gr.Button("開始預測", variant="primary")
                with gr.Column(scale=2):
                    json_in = gr.Code(
                        value=json.dumps(
                            {k: v for k, v in SAMPLES[0].items() if k not in ("true_class", "label_name")},
                            indent=2,
                        ),
                        language="json",
                        label="交易特徵 JSON（含 Time, V1~V28, Amount）",
                    )
            with gr.Row():
                out_label = gr.Textbox(label="判定結果", interactive=False)
                out_prob = gr.Number(label="預測盜刷機率", interactive=False)
            out_detail = gr.Textbox(label="詳細資訊", lines=4, interactive=False)

            # 綁定按鈕點擊事件
            load_btn.click(load_sample, inputs=[sample_dd], outputs=[json_in, sample_hint])
            predict_btn.click(predict_single, inputs=[json_in, threshold_sl], outputs=[out_label, out_prob, out_detail])

        # 分頁 2：第一階段 30 種模型結果比較與篩選
        with gr.Tab("30 種模型實驗比較"):
            strat_radio = gr.Radio(
                choices=["全部 (30)", "Original", "SMOTE", "ADASYN"],
                value="全部 (30)",
                label="依採樣策略篩選",
            )
            tbl_30 = gr.Dataframe(
                value=filter_30("全部 (30)"),
                label="10 種演算法 × 3 種採樣策略完整結果（依 F1-Score 排序）",
                interactive=False,
            )
            strat_radio.change(filter_30, inputs=[strat_radio], outputs=[tbl_30])
            with gr.Row():
                gr.Image(str(CHARTS_DIR / "04_f1_all_30.png"), label="30 模型 F1-Score 比較")
                gr.Image(str(CHARTS_DIR / "06_sampling_effect.png"), label="SMOTE / ADASYN 平均影響")

        # 分頁 3：第二階段進階降維實驗（PCA / t-SNE / UMAP）
        with gr.Tab("進階降維實驗 (PCA / t-SNE / UMAP)"):
            gr.Markdown(
                "> 註：`t-SNE (2D)*` 因 scikit-learn 不支援 `.transform()`，於 20,000 筆分層子集採轉導式嵌入對照；`PCA` 與 `UMAP` 皆嚴格僅在訓練集 `fit()`。"
            )
            gr.Dataframe(value=DF_DR_SUB.round(4), label="子集 20,000 筆：降維方法搭配 Top 3 演算法比較", interactive=False)
            gr.Dataframe(value=DF_DR_PCA.round(4), label="全量 284,807 筆：PCA 維度驗證", interactive=False)
            with gr.Row():
                gr.Image(str(CHARTS_DIR / "09_dr_2d_comparison.png"), label="2D 投影分佈比較")
                gr.Image(str(CHARTS_DIR / "10_dr_model_comparison.png"), label="降維方法模型表現比較")
            gr.Image(str(CHARTS_DIR / "11_full_pca_variance_and_perf.png"), label="PCA 解釋變異與效能曲線")

        # 分頁 4：EDA 與模型評估圖表總覽
        with gr.Tab("視覺化圖表總覽"):
            with gr.Row():
                gr.Image(str(CHARTS_DIR / "01_class_distribution.png"), label="類別不平衡分佈")
                gr.Image(str(CHARTS_DIR / "07_confusion_matrix_best.png"), label="最佳模型混淆矩陣")
            with gr.Row():
                gr.Image(str(CHARTS_DIR / "08_roc_pr_curves_top5.png"), label="Top 5 ROC & PR 曲線")
                gr.Image(str(CHARTS_DIR / "13_feature_importance_best.png"), label="前 15 大重要特徵")
            with gr.Row():
                gr.Image(str(CHARTS_DIR / "02_amount_distribution.png"), label="交易金額分佈")
                gr.Image(str(CHARTS_DIR / "03_time_distribution.png"), label="交易時間分佈")

    return demo


if __name__ == "__main__":
    app = build_app()
    # 僅監聽本機 7860 連接埠，不自動建立公開 share 隧道
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
