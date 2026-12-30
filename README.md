# A130E113_CreditCardAnomalyDetection_20261230_AGY

信用卡交易異常偵測完整專案（學號：`A130E113`｜日期：`2026-12-30`）。

## 專案特色

1. **演算法與程式碼文件（[`algorithms/`](algorithms/00_INDEX.md)）**：10 種基本演算法（含 Random Forest、Extra Trees、AdaBoost、HistGradientBoosting 四種 Ensemble Learning）、SMOTE/ADASYN 採樣與 PCA/t-SNE/UMAP 進階降維原理與程式碼。
2. **完整 30 種模型實驗（[`RESULTS.md`](RESULTS.md)）**：10 種演算法 × 3 種採樣策略（Original / SMOTE / ADASYN），嚴格防資料洩漏切分與評估。
3. **進階降維實驗**：比較 **PCA**、**t-SNE**、**UMAP** 搭配 Top 3 最佳基礎演算法（子集 20,000 筆公平基準 + 全量 284,807 筆 PCA 驗證）。
4. **Gradio 互動網站**：[`app_gradio.py`](app_gradio.py)（經典輕量 `gr.Blocks` 架構）。
5. **FastAPI REST API 服務**：[`app_fastapi.py`](app_fastapi.py)（含 `/health`、`/models`、`/dr_results`、`/samples`、`/predict`、`/predict_batch`）。
6. **可部署靜態網站**：[`public/`](public/index.html)（含 Firebase Hosting / Cloudflare Pages / GitHub Pages 設定檔）。
7. **專案報告文件**：
   - PPT 簡報報告（40+ 頁）：`reports/A130E113_CreditCardAnomalyDetection_20261230_AGY_報告.pptx`
   - Word 說明文件：`reports/A130E113_CreditCardAnomalyDetection_20261230_AGY_專案說明書.docx`
8. **GitHub 上傳 / 部署 / Google Drive 備份腳本**：`scripts/` 目錄。

## 快速啟動

```powershell
# 啟動虛擬環境
.\.venv\Scripts\Activate.ps1

# 1. 下載 creditcard.csv 資料集（自動由官方公開鏡像下載，備援 OpenML）
python src\download_dataset.py

# 2. 執行 30 模型 + PCA / t-SNE / UMAP 全部實驗並產出圖表
python src\run_all_experiments.py

# 3. 啟動 Gradio 互動網站（http://127.0.0.1:7860）
python app_gradio.py

# 4. 啟動 FastAPI REST API（http://127.0.0.1:8000/docs）
uvicorn app_fastapi:app --host 127.0.0.1 --port 8000
```

## 部署與備份

```powershell
# 上傳至 GitHub（需先安裝 git / gh 並登入）
.\scripts\deploy_github.ps1

# 部署靜態網站（可選 github-pages / firebase / cloudflare）
.\scripts\deploy_pages.ps1 -Target github-pages

# 打包並備份至 Google Drive
.\scripts\backup_gdrive.ps1
```

> 註：GitHub Pages / Firebase Hosting / Cloudflare Pages 僅託管靜態網站（`public/`）；若需常駐託管 Python `Gradio` / `FastAPI` 後端，可使用根目錄 [`Dockerfile`](Dockerfile) 部署至 Google Cloud Run 或 Hugging Face Spaces。
