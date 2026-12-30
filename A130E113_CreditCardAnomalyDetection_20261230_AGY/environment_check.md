# 本機 Python 套件檢查與環境規劃

- **檢查日期**：`2026-12-30`
- **系統直譯器**：`C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe`（Python `3.10.6`）
- **本專案隔離虛擬環境**：`D:\A130E113_CreditCardAnomalyDetection_20261230_AGY\.venv`

## 專案所需套件 vs 本機系統環境檢查

| 所需套件 | 用途 | 系統 Python 3.10.6 狀態 | 處理方式 |
| :--- | :--- | :--- | :--- |
| `numpy` | 數值與矩陣運算 | 未安裝 | 於 `.venv` 安裝 |
| `pandas` | 資料表處理與 CSV 讀寫 | 未安裝 | 於 `.venv` 安裝 |
| `scipy` | 科學運算（scikit-learn / UMAP 相依） | 未安裝 | 於 `.venv` 安裝 |
| `scikit-learn` | 10 種分類器、PCA、t-SNE、評估指標 | 未安裝 | 於 `.venv` 安裝 |
| `imbalanced-learn` | `SMOTE`、`ADASYN` 過採樣 | 未安裝 | 於 `.venv` 安裝 |
| `umap-learn` | `UMAP` 非線性降維 | 未安裝 | 於 `.venv` 安裝 |
| `joblib` | 模型與 Scaler 儲存／載入 | 未安裝 | 於 `.venv` 安裝 |
| `matplotlib` | 實驗圖表與降維散佈圖產製 | 未安裝 | 於 `.venv` 安裝 |
| `Pillow` | 影像處理與圖表嵌入 | 未安裝 | 於 `.venv` 安裝 |
| `gradio` | 互動式 Web 展示介面 | 未安裝 | 於 `.venv` 安裝 |
| `fastapi` | REST API 服務 | 未安裝 | 於 `.venv` 安裝 |
| `uvicorn` | ASGI 伺服器（執行 FastAPI） | 未安裝 | 於 `.venv` 安裝 |
| `pydantic` | FastAPI 資料驗證 | 未安裝 | 於 `.venv` 安裝 |
| `python-pptx` | 自動產製 PPT 專案成果報告（30–100 頁） | 未安裝 | 於 `.venv` 安裝 |
| `python-docx` | 自動產製 Word 專案說明報告 | 未安裝 | 於 `.venv` 安裝 |
| `requests` | 下載公開資料集 | 未安裝 | 於 `.venv` 安裝 |

> 系統 Python 3.10.6 原先僅安裝 `colorama`、`docx2pdf`、`pip`、`pywin32`、`setuptools`、`tqdm` 共 6 個套件；另外既有 `D:\A130E113_CreditCardAnomalyDetection_20261223\.venv` 所指向的 `uv` Python 3.12 基礎直譯器已不存在，因此本專案新建獨立且可正常執行的 Python 3.10.6 `.venv` 並統一安裝上述相依套件（不污染系統全域環境）。

## 外部部署與備份工具檢查

| 工具 | 檢查結果 | 說明 |
| :--- | :--- | :--- |
| `git` / `gh` | 未安裝 | 已提供 `scripts/deploy_github.ps1` 一鍵上傳腳本 |
| `node` / `npx` / `firebase` / `wrangler` | 未安裝 | 已提供 `public/` 靜態網站與 `firebase.json` / `wrangler.toml` / `scripts/deploy_pages.ps1` |
| Google Drive Desktop (`G:\` / `DriveFS`) | 未安裝／未掛載 | 已提供 `backup/` 完整壓縮備份檔與 `scripts/backup_gdrive.ps1` |
| `LibreOffice` | 已安裝（`C:\Program Files\LibreOffice`） | 可用於驗證產出之 PPTX / DOCX 轉檔與排版 |
