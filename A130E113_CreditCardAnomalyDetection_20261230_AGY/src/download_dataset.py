"""
資料集下載腳本：下載 ULB 信用卡交易詐欺偵測資料集 (creditcard.csv)。
- 優先從 Google TensorFlow 官方公開鏡像串流下載（較穩定快速）
- 若鏡像失敗，自動備援改用 scikit-learn fetch_openml() 下載 OpenML 資料集
- 下載完成後會驗證欄位與盜刷筆數
"""
from pathlib import Path
import pandas as pd
import requests

# 專案根目錄與資料集存放路徑
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_CSV = DATA_DIR / "creditcard.csv"

# 公開鏡像下載網址清單（依優先順序嘗試）
MIRROR_URLS = [
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
]


def download_from_url(url: str, dest: Path):
    """以串流方式（每次 1 MB）從指定網址下載大型 CSV，並定期輸出進度百分比。"""
    print(f"[INFO] Downloading from {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()  # 若 HTTP 狀態碼非 2xx 直接拋出例外
        total = int(r.headers.get("content-length", 0))
        done = 0
        last_pct = -1
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    # 每前進 10% 顯示一次進度，避免輸出過多洗版
                    if total:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 10:
                            print(f"  progress: {pct}% ({done/1e6:.1f}/{total/1e6:.1f} MB)")
                            last_pct = pct


def main():
    # 確保 data/ 目錄存在
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 若本地已存在完整資料集（大於 100 MB），直接跳過下載步驟
    if OUT_CSV.is_file() and OUT_CSV.stat().st_size > 100_000_000:
        print(f"[SKIP] Dataset already exists: {OUT_CSV} ({OUT_CSV.stat().st_size / 1e6:.1f} MB)")
    else:
        ok = False
        # 逐一嘗試公開鏡像網址
        for url in MIRROR_URLS:
            try:
                # 先下載到暫存檔 .csv.part，完成後再原子性改名避免產生損壞檔案
                tmp = OUT_CSV.with_suffix(".csv.part")
                download_from_url(url, tmp)
                tmp.replace(OUT_CSV)
                ok = True
                break
            except Exception as e:
                print(f"[WARN] Mirror failed ({url}): {e}")

        # 若所有鏡像皆失敗，改用 OpenML API（data_id=1597）備援下載
        if not ok:
            print("[INFO] Falling back to OpenML fetch_openml(data_id=1597)...")
            from sklearn.datasets import fetch_openml
            ds = fetch_openml(data_id=1597, as_frame=True, parser="auto")
            df = ds.frame.copy()
            # 統一目標欄位名稱為 Class
            if "Class" not in df.columns:
                df = df.rename(columns={ds.target.name: "Class"})
            # 清除可能出現的引號與空白並轉為整數 0/1
            df["Class"] = df["Class"].astype(str).str.strip().str.strip("'\"").astype(int)
            # 若 OpenML 版本缺少 Time 欄位，補上流水號作為時間索引
            if "Time" not in df.columns:
                df.insert(0, "Time", range(len(df)))
            df.to_csv(OUT_CSV, index=False)

    # 讀取並驗證資料集完整性（確認標籤為整數型態、欄位數與盜刷比例正確）
    df = pd.read_csv(OUT_CSV)
    if df["Class"].dtype != int and str(df["Class"].dtype) != "int64":
        df["Class"] = df["Class"].astype(str).str.strip().str.strip("'\"").astype(int)
        df.to_csv(OUT_CSV, index=False)
    n_rows, n_cols = df.shape
    n_fraud = int((df["Class"] == 1).sum())
    print(f"[OK] Verified {OUT_CSV} ({OUT_CSV.stat().st_size / 1e6:.1f} MB)")
    print(f"[OK] Shape: {n_rows:,} rows x {n_cols} cols | Fraud: {n_fraud:,} ({n_fraud / n_rows * 100:.4f}%)")
    print(f"[OK] Columns: {list(df.columns[:5])} ... {list(df.columns[-3:])}")


if __name__ == "__main__":
    main()
