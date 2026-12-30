"""
信用卡交易異常偵測 — 完整實驗訓練與視覺化管線
- 第零階段 (EDA)：繪製類別不平衡、交易金額、交易時間分佈圖
- 第一階段 (30 模型)：10 種基本演算法 × 3 種採樣策略（Original / SMOTE / ADASYN）
- 第二階段 (進階降維)：挑選 Top 3 基礎演算法，搭配 PCA、t-SNE、UMAP 進行比較
  * 全量資料集（284,807 筆）：驗證 PCA (5, 10, 15, 20D)
  * 公平子集（20,000 筆）：比較 Baseline(30D) / PCA(2D,10D) / t-SNE(2D)* / UMAP(2D,10D)
- 輸出結果：CSV/JSON 指標、最佳模型 (.joblib)、StandardScaler、13 張圖表與 RESULTS.md
"""
from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# 設定 Matplotlib 繁體中文字型（微軟正黑體），並修正負號顯示問題
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 專案目錄與輸出路徑初始化
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
OUT_DIR = ROOT / "outputs"
CHARTS_DIR = OUT_DIR / "charts"
MODELS_DIR = ROOT / "models"
PUBLIC_DIR = ROOT / "public"
PUBLIC_CHARTS = PUBLIC_DIR / "charts"

for d in (OUT_DIR, CHARTS_DIR, MODELS_DIR, PUBLIC_DIR, PUBLIC_CHARTS):
    d.mkdir(parents=True, exist_ok=True)


# 第一階段 10 種基本演算法定義（包含 4 種 Ensemble Learning：RF / ET / AdaBoost / HistGB）
BASE_ALGORITHMS = [
    {
        "key": "LogisticRegression",
        "zh": "邏輯迴歸",
        "category": "線性模型",
        "factory": lambda: LogisticRegression(max_iter=500, random_state=42),
    },
    {
        "key": "DecisionTree",
        "zh": "決策樹",
        "category": "樹狀模型",
        "factory": lambda: DecisionTreeClassifier(max_depth=12, random_state=42),
    },
    {
        "key": "RandomForest",
        "zh": "隨機森林",
        "category": "Ensemble (Bagging)",
        "factory": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=16, n_jobs=-1, random_state=42
        ),
    },
    {
        "key": "ExtraTrees",
        "zh": "極端隨機樹",
        "category": "Ensemble (Bagging)",
        "factory": lambda: ExtraTreesClassifier(
            n_estimators=100, max_depth=18, n_jobs=-1, random_state=42
        ),
    },
    {
        "key": "AdaBoost",
        "zh": "自適應提升",
        "category": "Ensemble (Boosting)",
        "factory": lambda: AdaBoostClassifier(
            n_estimators=50, learning_rate=0.5, random_state=42
        ),
    },
    {
        "key": "HistGradientBoosting",
        "zh": "直方圖梯度提升",
        "category": "Ensemble (Boosting)",
        "factory": lambda: HistGradientBoostingClassifier(
            max_iter=150, max_depth=10, learning_rate=0.08, random_state=42
        ),
    },
    {
        "key": "LinearSVC",
        "zh": "線性支援向量機",
        "category": "間隔分類器",
        "factory": lambda: CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=2000, random_state=42),
            method="sigmoid",
            cv=3,
        ),
    },
    {
        "key": "GaussianNB",
        "zh": "高斯貝氏分類器",
        "category": "機率模型",
        "factory": lambda: GaussianNB(),
    },
    {
        "key": "SGDClassifier",
        "zh": "隨機梯度下降分類器",
        "category": "線性模型",
        "factory": lambda: SGDClassifier(
            loss="log_loss", max_iter=1000, tol=1e-3, random_state=42
        ),
    },
    {
        "key": "MLPClassifier",
        "zh": "多層感知器類神經網路",
        "category": "神經網路",
        "factory": lambda: MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=25,
            early_stopping=True,
            random_state=42,
        ),
    },
]

ALGO_MAP = {a["key"]: a for a in BASE_ALGORITHMS}


def evaluate_model(model, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    """於未見過的測試集上計算分類與排序指標（含預測耗時與混淆矩陣四格數值）。"""
    t0 = time.perf_counter()
    y_pred = model.predict(X_te)
    # 優先使用 predict_proba 輸出盜刷機率；若無則以 Sigmoid 轉換 decision_function
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X_te)
        y_prob = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
    else:
        y_prob = y_pred.astype(float)
    pred_ms = (time.perf_counter() - t0) * 1000.0

    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "recall": float(recall_score(y_te, y_pred, zero_division=0)),
        "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_te, y_prob)),
        "pr_auc": float(average_precision_score(y_te, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predict_ms": round(pred_ms, 2),
        "_y_prob": y_prob,
    }


def save_chart(name: str):
    """儲存圖表至 outputs/charts/，並同步複製一份到 public/charts/ 供靜態網站使用。"""
    p = CHARTS_DIR / name
    plt.tight_layout()
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    shutil.copy2(p, PUBLIC_CHARTS / name)
    print(f"  [CHART] {name}")


def plot_eda_charts(df: pd.DataFrame):
    """繪製資料探索圖表：類別不平衡比例、交易金額分佈 (log1p)、交易時間分佈。"""
    print("\n[STAGE 0] Generating EDA charts...")
    counts = df["Class"].value_counts().sort_index()
    # 01 Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#2563EB", "#DC2626"]
    labels = ["正常交易 (Class=0)", "盜刷交易 (Class=1)"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55)
    axes[0].set_title("信用卡交易類別數量（線性尺度）", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("交易筆數")
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 3000, f"{v:,}\n({v/len(df)*100:.4f}%)", ha="center", fontsize=10)
    axes[1].bar(labels, counts.values, color=colors, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_title("信用卡交易類別數量（對數尺度 Log Scale）", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("交易筆數 (log)")
    for i, v in enumerate(counts.values):
        axes[1].text(i, v * 1.4, f"{v:,}", ha="center", fontsize=10)
    save_chart("01_class_distribution.png")

    # 02 Amount Distribution
    fig, ax = plt.subplots(figsize=(10, 4.5))
    normal_amt = df.loc[df["Class"] == 0, "Amount"]
    fraud_amt = df.loc[df["Class"] == 1, "Amount"]
    ax.hist(np.log1p(normal_amt), bins=50, density=True, alpha=0.55, color="#2563EB", label=f"正常交易 (中位數=${normal_amt.median():.2f})")
    ax.hist(np.log1p(fraud_amt), bins=40, density=True, alpha=0.65, color="#DC2626", label=f"盜刷交易 (中位數=${fraud_amt.median():.2f})")
    ax.set_title("交易金額分佈比較（log1p 轉換）", fontsize=12, fontweight="bold")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("機率密度")
    ax.legend()
    ax.grid(alpha=0.25)
    save_chart("02_amount_distribution.png")

    # 03 Time Distribution
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    axes[0].hist(df.loc[df["Class"] == 0, "Time"] / 3600.0, bins=48, color="#2563EB", alpha=0.75)
    axes[0].set_title("正常交易時間分佈（小時）", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("筆數")
    axes[0].grid(alpha=0.25)
    axes[1].hist(df.loc[df["Class"] == 1, "Time"] / 3600.0, bins=48, color="#DC2626", alpha=0.8)
    axes[1].set_title("盜刷交易時間分佈（小時）", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("距起始時間（小時）")
    axes[1].set_ylabel("筆數")
    axes[1].grid(alpha=0.25)
    save_chart("03_time_distribution.png")


def plot_stage1_charts(
    df_res: pd.DataFrame,
    y_test: np.ndarray,
    curves_data: dict,
    best_row: dict,
    best_model,
    feature_cols: list[str],
):
    print("\n[STAGE 1] Generating 30-model comparison charts...")
    color_map = {"Original": "#1D4ED8", "SMOTE": "#059669", "ADASYN": "#D97706"}

    # 04 All 30 F1 horizontal bar
    d_sorted = df_res.sort_values("f1", ascending=True)
    labels = [f"{r.algorithm} ({r.sampling})" for r in d_sorted.itertuples()]
    cols = [color_map[r.sampling] for r in d_sorted.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.barh(labels, d_sorted["f1"], color=cols, height=0.72)
    ax.set_xlabel("F1-Score")
    ax.set_xlim(0, min(1.05, d_sorted["f1"].max() + 0.14))
    ax.set_title("全部 30 種模型 F1-Score 完整比較（10 演算法 × 3 採樣策略）", fontsize=13, fontweight="bold")
    for idx, val in enumerate(d_sorted["f1"]):
        ax.text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color_map.values()]
    ax.legend(handles, color_map.keys(), title="採樣策略", loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    save_chart("04_f1_all_30.png")

    # 05 Top 10 grouped metrics
    top10 = df_res.head(10).iloc[::-1]
    lbls = [f"{r.algorithm} ({r.sampling})" for r in top10.itertuples()]
    y = np.arange(len(lbls))
    h = 0.2
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.barh(y + 1.5 * h, top10["f1"], h, label="F1-Score", color="#1D4ED8")
    ax.barh(y + 0.5 * h, top10["pr_auc"], h, label="PR-AUC", color="#7C3AED")
    ax.barh(y - 0.5 * h, top10["precision"], h, label="Precision", color="#059669")
    ax.barh(y - 1.5 * h, top10["recall"], h, label="Recall", color="#D97706")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("分數")
    ax.set_title("Top 10 模型關鍵指標比較（依 F1-Score 排序）", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", ncol=2)
    ax.grid(axis="x", alpha=0.25)
    save_chart("05_top10_f1_prauc.png")

    # 06 Sampling effect average
    grp = df_res.groupby("sampling")[["precision", "recall", "f1", "roc_auc", "pr_auc"]].mean().reindex(["Original", "SMOTE", "ADASYN"])
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(grp.columns))
    w = 0.25
    metric_names = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    for i, strat in enumerate(["Original", "SMOTE", "ADASYN"]):
        vals = grp.loc[strat].values
        bars = ax.bar(x + (i - 1) * w, vals, w, label=strat, color=color_map[strat])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("10 種演算法平均分數")
    ax.set_title("採樣策略平均影響比較（Original vs SMOTE vs ADASYN）", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_chart("06_sampling_effect.png")

    # 07 Best model confusion matrix
    cm = np.array([[best_row["tn"], best_row["fp"]], [best_row["fn"], best_row["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["預測：正常 (0)", "預測：盜刷 (1)"], fontsize=10)
    ax.set_yticklabels(["實際：正常 (0)", "實際：盜刷 (1)"], fontsize=10)
    thresh = cm.max() / 2.0
    lbl_text = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{lbl_text[i][j]}\n{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#0F172A",
            )
    ax.set_title(
        f"最佳模型混淆矩陣\n{best_row['algorithm']} ({best_row['sampling']}) | F1={best_row['f1']:.4f}",
        fontsize=12,
        fontweight="bold",
    )
    plt.colorbar(im, ax=ax, fraction=0.046)
    save_chart("07_confusion_matrix_best.png")

    # 08 ROC & PR curves Top 5
    top5_keys = [f"{r.algorithm}__{r.sampling}" for r in df_res.head(5).itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    palette = ["#1D4ED8", "#DC2626", "#059669", "#7C3AED", "#D97706"]
    for key, col in zip(top5_keys, palette):
        y_prob = curves_data[key]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_v = roc_auc_score(y_test, y_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
        pr_v = average_precision_score(y_test, y_prob)
        lbl = key.replace("__", " / ")
        axes[0].plot(fpr, tpr, color=col, lw=1.8, label=f"{lbl} (AUC={roc_v:.4f})")
        axes[1].plot(rec_c, prec_c, color=col, lw=1.8, label=f"{lbl} (AP={pr_v:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_title("Top 5 模型 ROC 曲線", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Top 5 模型 Precision-Recall 曲線", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.25)
    save_chart("08_roc_pr_curves_top5.png")

    # 12 Training time comparison
    d_time = df_res.sort_values("train_sec", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.barh(
        [f"{r.algorithm} ({r.sampling})" for r in d_time.itertuples()],
        d_time["train_sec"],
        color=[color_map[r.sampling] for r in d_time.itertuples()],
        height=0.72,
    )
    ax.set_xlabel("訓練耗時（秒）")
    ax.set_title("全部 30 種模型訓練時間比較", fontsize=13, fontweight="bold")
    for idx, val in enumerate(d_time["train_sec"]):
        ax.text(val + max(d_time["train_sec"].max() * 0.01, 0.05), idx, f"{val:.2f}s", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    save_chart("12_training_time_comparison.png")

    # 13 Feature importance (if available on best model)
    if hasattr(best_model, "feature_importances_"):
        imps = best_model.feature_importances_
        order = np.argsort(imps)[-15:]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.barh([feature_cols[i] for i in order], imps[order], color="#0F766E")
        ax.set_title(f"最佳模型前 15 大重要特徵（{best_row['algorithm']} / {best_row['sampling']}）", fontsize=12, fontweight="bold")
        ax.set_xlabel("特徵重要性 (Gini Importance)")
        for idx, val in enumerate(imps[order]):
            ax.text(val + 0.002, idx, f"{val:.4f}", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
        save_chart("13_feature_importance_best.png")
    elif hasattr(best_model, "coef_"):
        imps = np.abs(best_model.coef_[0])
        order = np.argsort(imps)[-15:]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.barh([feature_cols[i] for i in order], imps[order], color="#0F766E")
        ax.set_title(f"最佳模型前 15 大絕對權重特徵（{best_row['algorithm']} / {best_row['sampling']}）", fontsize=12, fontweight="bold")
        ax.set_xlabel("|Coefficient|")
        ax.grid(axis="x", alpha=0.25)
        save_chart("13_feature_importance_best.png")


def run_stage2_dr(
    df: pd.DataFrame,
    feature_cols: list[str],
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    top3_algos: list[dict],
):
    """第二階段進階降維實驗：比較 PCA、t-SNE*、UMAP 搭配前項最佳 Top 3 基礎演算法。"""
    print("\n[STAGE 2] Running Advanced Dimension Reduction experiments (PCA / t-SNE / UMAP)...")
    print("  Top 3 base algorithms selected:", [f"{a['algorithm']} ({a['sampling']})" for a in top3_algos])

    # ---- Part A: Full dataset PCA variance + performance (n=5,10,15,20) ----
    pca_full = PCA(random_state=42).fit(X_train_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    full_pca_rows = []
    pca_dims = [5, 10, 15, 20]
    for n_comp in pca_dims:
        print(f"  [Full PCA n={n_comp}] fitting PCA on {len(X_train_scaled):,} rows...")
        t_dr = time.perf_counter()
        pca = PCA(n_components=n_comp, random_state=42)
        Xtr_p = pca.fit_transform(X_train_scaled)
        Xte_p = pca.transform(X_test_scaled)
        dr_sec = time.perf_counter() - t_dr
        ev = float(pca.explained_variance_ratio_.sum())
        for item in top3_algos:
            algo_key = item["algorithm"]
            sampler_name = item["sampling"]
            if sampler_name == "SMOTE":
                Xtr_fit, ytr_fit = SMOTE(random_state=42).fit_resample(Xtr_p, y_train)
            elif sampler_name == "ADASYN":
                Xtr_fit, ytr_fit = ADASYN(random_state=42).fit_resample(Xtr_p, y_train)
            else:
                Xtr_fit, ytr_fit = Xtr_p, y_train
            model = ALGO_MAP[algo_key]["factory"]()
            t0 = time.perf_counter()
            model.fit(Xtr_fit, ytr_fit)
            train_sec = time.perf_counter() - t0
            m = evaluate_model(model, Xte_p, y_test)
            m.pop("_y_prob", None)
            row = {
                "dataset": "Full (284,807)",
                "dr_method": f"PCA ({n_comp}D)",
                "n_components": n_comp,
                "explained_var": round(ev, 4),
                "dr_sec": round(dr_sec, 2),
                "algorithm": algo_key,
                "sampling": sampler_name,
                "train_sec": round(train_sec, 2),
                **m,
            }
            full_pca_rows.append(row)
            print(f"    {algo_key} ({sampler_name}) + PCA({n_comp}D) -> F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f}")

    df_full_pca = pd.DataFrame(full_pca_rows)
    df_full_pca.to_csv(OUT_DIR / "results_dr_full_pca.csv", index=False, encoding="utf-8-sig")

    # ---- Part B: Fair stratified subset benchmark (all 492 fraud + 19,508 normal = 20,000 rows) ----
    print("  [Subset 20,000] Preparing stratified subset (all 492 frauds + 19,508 normals)...")
    fraud_df = df[df["Class"] == 1]
    normal_df = df[df["Class"] == 0].sample(n=19508, random_state=42)
    sub_df = pd.concat([fraud_df, normal_df], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    X_sub = sub_df[feature_cols].to_numpy(dtype=np.float32)
    y_sub = sub_df["Class"].to_numpy(dtype=int)

    # Split first for leak-free PCA / UMAP / Baseline
    idx_all = np.arange(len(sub_df))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.2, stratify=y_sub, random_state=42)
    scaler_sub = StandardScaler()
    X_sub_tr = scaler_sub.fit_transform(X_sub[idx_tr])
    X_sub_te = scaler_sub.transform(X_sub[idx_te])
    X_sub_all_scaled = scaler_sub.transform(X_sub)
    y_sub_tr, y_sub_te = y_sub[idx_tr], y_sub[idx_te]

    # Compute 2D embeddings for visualization (PCA/UMAP fit on train, t-SNE transductive on subset)
    print("  [DR] Computing PCA(2D), PCA(10D)...")
    t0 = time.perf_counter()
    pca2 = PCA(n_components=2, random_state=42)
    pca2_tr = pca2.fit_transform(X_sub_tr)
    pca2_te = pca2.transform(X_sub_te)
    pca2_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    pca10 = PCA(n_components=10, random_state=42)
    pca10_tr = pca10.fit_transform(X_sub_tr)
    pca10_te = pca10.transform(X_sub_te)
    pca10_sec = time.perf_counter() - t0

    print("  [DR] Computing t-SNE(2D) on 8,000-row stratified visual slice + 20,000-row transductive eval...")
    # Using full 20k with init='pca' is feasible in ~30-60s on modern CPU
    t0 = time.perf_counter()
    tsne2 = TSNE(
        n_components=2,
        perplexity=30,
        max_iter=600,
        init="pca",
        learning_rate="auto",
        random_state=42,
        n_jobs=-1,
    )
    tsne_all = tsne2.fit_transform(X_sub_all_scaled)
    tsne2_sec = time.perf_counter() - t0
    tsne2_tr, tsne2_te = tsne_all[idx_tr], tsne_all[idx_te]
    print(f"    t-SNE(2D) finished in {tsne2_sec:.1f}s")

    print("  [DR] Computing UMAP(2D) and UMAP(10D) (fit on train, transform test)...")
    t0 = time.perf_counter()
    umap2 = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    umap2_tr = umap2.fit_transform(X_sub_tr)
    umap2_te = umap2.transform(X_sub_te)
    umap2_sec = time.perf_counter() - t0
    print(f"    UMAP(2D) finished in {umap2_sec:.1f}s")

    t0 = time.perf_counter()
    umap10 = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.1, random_state=42)
    umap10_tr = umap10.fit_transform(X_sub_tr)
    umap10_te = umap10.transform(X_sub_te)
    umap10_sec = time.perf_counter() - t0
    print(f"    UMAP(10D) finished in {umap10_sec:.1f}s")

    dr_datasets = [
        ("None (30D Baseline)", 30, 0.0, X_sub_tr, X_sub_te, "fit_transform"),
        ("PCA (2D)", 2, pca2_sec, pca2_tr, pca2_te, "fit_transform"),
        ("PCA (10D)", 10, pca10_sec, pca10_tr, pca10_te, "fit_transform"),
        ("t-SNE (2D)*", 2, tsne2_sec, tsne2_tr, tsne2_te, "transductive"),
        ("UMAP (2D)", 2, umap2_sec, umap2_tr, umap2_te, "fit_transform"),
        ("UMAP (10D)", 10, umap10_sec, umap10_tr, umap10_te, "fit_transform"),
    ]

    subset_rows = []
    for dr_name, n_comp, dr_sec, Xtr_d, Xte_d, mode in dr_datasets:
        for item in top3_algos:
            algo_key = item["algorithm"]
            sampler_name = item["sampling"]
            if sampler_name == "SMOTE":
                Xtr_fit, ytr_fit = SMOTE(random_state=42).fit_resample(Xtr_d, y_sub_tr)
            elif sampler_name == "ADASYN":
                Xtr_fit, ytr_fit = ADASYN(random_state=42).fit_resample(Xtr_d, y_sub_tr)
            else:
                Xtr_fit, ytr_fit = Xtr_d, y_sub_tr
            model = ALGO_MAP[algo_key]["factory"]()
            t0 = time.perf_counter()
            model.fit(Xtr_fit, ytr_fit)
            train_sec = time.perf_counter() - t0
            m = evaluate_model(model, Xte_d, y_sub_te)
            m.pop("_y_prob", None)
            subset_rows.append({
                "dataset": "Subset (20,000)",
                "dr_method": dr_name,
                "n_components": n_comp,
                "eval_mode": mode,
                "dr_sec": round(dr_sec, 2),
                "algorithm": algo_key,
                "sampling": sampler_name,
                "train_sec": round(train_sec, 2),
                **m,
            })
            print(f"    {dr_name:20s} | {algo_key:20s} ({sampler_name:8s}) -> F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f}")

    df_sub = pd.DataFrame(subset_rows)
    df_sub.to_csv(OUT_DIR / "results_dr_subset.csv", index=False, encoding="utf-8-sig")

    # Save PCA(10) and UMAP(10) artifacts on subset? Save full PCA(10) explainer metadata too
    dr_summary = {
        "top3_base_algorithms": top3_algos,
        "full_pca_cum_var": [round(float(v), 5) for v in cum_var],
        "full_pca_results": full_pca_rows,
        "subset_results": subset_rows,
        "tsne_note": "scikit-learn TSNE 不支援 transform()，因此 t-SNE (2D)* 採轉導式（於 20,000 筆子集嵌入後再切分訓練/測試集）對照。",
    }
    (OUT_DIR / "results_dr_combined.json").write_text(
        json.dumps(dr_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PUBLIC_DIR / "results_dr.json").write_text(
        json.dumps(dr_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- Charts 09, 10, 11 ----
    # 09 2D projection comparison (test set for PCA/UMAP, corresponding test slice for t-SNE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    emb_list = [
        ("PCA (2D)\n測試集投影", pca2_te, y_sub_te),
        ("t-SNE (2D)*\n轉導式嵌入（測試索引）", tsne2_te, y_sub_te),
        ("UMAP (2D)\n測試集投影", umap2_te, y_sub_te),
    ]
    for ax, (title, coords, yy) in zip(axes, emb_list):
        m0 = yy == 0
        m1 = yy == 1
        ax.scatter(coords[m0, 0], coords[m0, 1], s=6, alpha=0.28, color="#3B82F6", label="正常 (0)")
        ax.scatter(coords[m1, 0], coords[m1, 1], s=20, alpha=0.9, color="#DC2626", edgecolors="white", linewidths=0.3, label="盜刷 (1)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.2)
    save_chart("09_dr_2d_comparison.png")

    # 10 DR model comparison (F1 & PR-AUC grouped by DR method)
    dr_order = [d[0] for d in dr_datasets]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    algos_unique = [f"{a['algorithm']}" for a in top3_algos]
    x = np.arange(len(dr_order))
    w = 0.25
    palette = ["#1D4ED8", "#059669", "#D97706"]
    for i, item in enumerate(top3_algos):
        a_key = item["algorithm"]
        s_name = item["sampling"]
        sub_a = df_sub[(df_sub["algorithm"] == a_key) & (df_sub["sampling"] == s_name)].set_index("dr_method").reindex(dr_order)
        axes[0].bar(x + (i - 1) * w, sub_a["f1"], w, label=f"{a_key} ({s_name})", color=palette[i])
        axes[1].bar(x + (i - 1) * w, sub_a["pr_auc"], w, label=f"{a_key} ({s_name})", color=palette[i])
    for ax, title, yl in [
        (axes[0], "降維方法搭配 Top 3 演算法：F1-Score 比較（子集 20,000）", "F1-Score"),
        (axes[1], "降維方法搭配 Top 3 演算法：PR-AUC 比較（子集 20,000）", "PR-AUC"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(dr_order, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    save_chart("10_dr_model_comparison.png")

    # 11 Full PCA explained variance & performance curve
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    dims_all = np.arange(1, len(cum_var) + 1)
    axes[0].plot(dims_all, cum_var * 100, marker="o", ms=4, color="#1D4ED8", lw=2)
    axes[0].axhline(80, color="#D97706", ls="--", lw=1.2, label="80% 解釋變異")
    axes[0].axhline(95, color="#059669", ls="--", lw=1.2, label="95% 解釋變異")
    axes[0].set_title("PCA 主成分累積解釋變異比例（全量資料集）", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("主成分數量 (n_components)")
    axes[0].set_ylabel("累積解釋變異 (%)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    for i, item in enumerate(top3_algos):
        a_key = item["algorithm"]
        s_name = item["sampling"]
        sub_p = df_full_pca[(df_full_pca["algorithm"] == a_key) & (df_full_pca["sampling"] == s_name)].sort_values("n_components")
        axes[1].plot(sub_p["n_components"], sub_p["f1"], marker="o", lw=2, color=palette[i], label=f"{a_key} ({s_name})")
    axes[1].set_title("全量資料集 PCA 維度對 F1-Score 影響", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("PCA 主成分數量")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_xticks(pca_dims)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)
    save_chart("11_full_pca_variance_and_perf.png")

    return df_full_pca, df_sub, dr_summary


def write_results_md(df_res: pd.DataFrame, df_full_pca: pd.DataFrame, df_sub: pd.DataFrame, dataset_info: dict):
    top1 = df_res.iloc[0]
    lines = [
        "# 信用卡交易異常偵測 — 完整實驗結果報告",
        "",
        f"- **專案名稱**：`A130E113_CreditCardAnomalyDetection_20261230_AGY`",
        f"- **學號**：`A130E113`",
        f"- **資料集**：`creditcard.csv`（{dataset_info['n_rows']:,} 筆交易，{dataset_info['n_fraud']:,} 筆盜刷，盜刷率 `{dataset_info['fraud_rate']:.4f}%`）",
        f"- **切分方式**：分層 80/20（訓練集 {dataset_info['n_train']:,} 筆 / 測試集 {dataset_info['n_test']:,} 筆）",
        f"- **最佳模型**：`{top1['algorithm']} ({top1['sampling']})` — F1=`{top1['f1']:.4f}`、PR-AUC=`{top1['pr_auc']:.4f}`、ROC-AUC=`{top1['roc_auc']:.4f}`",
        "",
        "## 一、第一階段：30 種模型完整排行（依 F1-Score 降冪）",
        "",
        "| 排名 | 演算法 | 中文名稱 | 採樣策略 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 訓練秒數 |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(df_res.itertuples(), start=1):
        lines.append(
            f"| {rank} | `{r.algorithm}` | {r.algorithm_zh} | `{r.sampling}` | "
            f"{r.precision:.4f} | {r.recall:.4f} | **{r.f1:.4f}** | {r.roc_auc:.4f} | {r.pr_auc:.4f} | {r.train_sec:.2f} |"
        )

    lines += [
        "",
        "## 二、第二階段：進階降維實驗 — 子集 20,000 筆（PCA / t-SNE / UMAP）",
        "",
        "> 註：`t-SNE (2D)*` 因 scikit-learn `TSNE` 不支援 `transform()`，採用轉導式評估（於 20,000 筆分層子集嵌入後再切分訓練/測試集）；`PCA` 與 `UMAP` 皆嚴格僅在訓練集 `fit()`、測試集 `transform()`。",
        "",
        "| 降維方法 | 演算法 | 採樣策略 | 評估模式 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 降維秒數 |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in df_sub.sort_values(["dr_method", "f1"], ascending=[True, False]).itertuples():
        lines.append(
            f"| {r.dr_method} | `{r.algorithm}` | `{r.sampling}` | {r.eval_mode} | "
            f"{r.precision:.4f} | {r.recall:.4f} | **{r.f1:.4f}** | {r.roc_auc:.4f} | {r.pr_auc:.4f} | {r.dr_sec:.2f} |"
        )

    lines += [
        "",
        "## 三、全量資料集（284,807 筆）PCA 維度驗證",
        "",
        "| PCA 維度 | 累積解釋變異 | 演算法 | 採樣策略 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |",
        "| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in df_full_pca.sort_values(["n_components", "f1"], ascending=[True, False]).itertuples():
        lines.append(
            f"| {r.n_components} | {r.explained_var*100:.2f}% | `{r.algorithm}` | `{r.sampling}` | "
            f"{r.precision:.4f} | {r.recall:.4f} | **{r.f1:.4f}** | {r.roc_auc:.4f} | {r.pr_auc:.4f} |"
        )

    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("[OK] Wrote RESULTS.md")


def main():
    """主流程入口：讀資料 → EDA → 切分與標準化 → 30 模型訓練 → Top 3 降維實驗 → 輸出報告。"""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"找不到資料集：{DATA_PATH}，請先執行 src/download_dataset.py")

    print(f"[INFO] Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    n_rows = len(df)
    n_fraud = int((df["Class"] == 1).sum())
    print(f"[INFO] Loaded {n_rows:,} rows x {len(feature_cols)} features | Fraud: {n_fraud:,} ({n_fraud/n_rows*100:.4f}%)")

    # 步驟 1：產生探索性資料分析（EDA）圖表
    plot_eda_charts(df)

    # 步驟 2：先進行分層 80/20 切分（測試集永遠維持原始 0.1727% 盜刷率，避免資料洩漏）
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["Class"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # 步驟 3：僅於訓練集擬合 StandardScaler，再轉換訓練與測試集
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 步驟 4：僅對訓練集執行 SMOTE 與 ADASYN 過採樣，平衡正負樣本比例
    print("\n[STAGE 1] Preparing SMOTE & ADASYN resampled training sets...")
    t0 = time.perf_counter()
    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
    print(f"  SMOTE shape: {X_smote.shape} ({time.perf_counter()-t0:.1f}s)")
    t0 = time.perf_counter()
    X_adasyn, y_adasyn = ADASYN(random_state=42).fit_resample(X_train_scaled, y_train)
    print(f"  ADASYN shape: {X_adasyn.shape} ({time.perf_counter()-t0:.1f}s)")

    datasets = {
        "Original": (X_train_scaled, y_train),
        "SMOTE": (X_smote, y_smote),
        "ADASYN": (X_adasyn, y_adasyn),
    }

    rows = []
    curves_data = {}
    best_f1 = -1.0
    best_model = None
    best_row = None

    total = len(BASE_ALGORITHMS) * len(datasets)
    idx = 0
    for algo in BASE_ALGORITHMS:
        for s_name, (Xtr, ytr) in datasets.items():
            idx += 1
            t0 = time.perf_counter()
            model = algo["factory"]()
            model.fit(Xtr, ytr)
            train_sec = time.perf_counter() - t0
            metrics = evaluate_model(model, X_test_scaled, y_test)
            y_prob = metrics.pop("_y_prob")
            key = f"{algo['key']}__{s_name}"
            curves_data[key] = y_prob

            row = {
                "algorithm": algo["key"],
                "algorithm_zh": algo["zh"],
                "category": algo["category"],
                "sampling": s_name,
                "train_sec": round(train_sec, 2),
                **metrics,
            }
            rows.append(row)
            print(
                f"  [{idx:02d}/{total}] {algo['key']:20s} | {s_name:8s} | "
                f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} "
                f"ROC={row['roc_auc']:.4f} PR={row['pr_auc']:.4f} ({train_sec:.1f}s)"
            )
            if row["f1"] > best_f1:
                best_f1 = row["f1"]
                best_model = model
                best_row = row

    df_res = pd.DataFrame(rows).sort_values(["f1", "pr_auc"], ascending=[False, False]).reset_index(drop=True)
    df_res.to_csv(OUT_DIR / "results_30_models.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "results_30_models.json").write_text(
        json.dumps(df_res.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (PUBLIC_DIR / "results.json").write_text(
        json.dumps(df_res.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save best model & scaler & meta
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    dataset_info = {
        "n_rows": n_rows,
        "n_normal": n_rows - n_fraud,
        "n_fraud": n_fraud,
        "fraud_rate": round(n_fraud / n_rows * 100, 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(feature_cols),
    }
    meta = {
        "project": "A130E113_CreditCardAnomalyDetection_20261230_AGY",
        "student_id": "A130E113",
        "date": "2026-12-30",
        "feature_cols": feature_cols,
        "best_model": best_row,
        "dataset": dataset_info,
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save sample transactions (5 fraud + 5 normal from test set)
    test_fraud_idx = np.where(y_test == 1)[0][:5]
    test_norm_idx = np.where(y_test == 0)[0][:5]
    samples = []
    for label_name, idxs in [("盜刷 (Class=1)", test_fraud_idx), ("正常 (Class=0)", test_norm_idx)]:
        for i in idxs:
            rec = {col: round(float(X_test[i, j]), 6) for j, col in enumerate(feature_cols)}
            rec["true_class"] = int(y_test[i])
            rec["label_name"] = label_name
            samples.append(rec)
    (OUT_DIR / "sample_transactions.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    (PUBLIC_DIR / "sample_transactions.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_stage1_charts(df_res, y_test, curves_data, best_row, best_model, feature_cols)

    # Pick Top 3 DISTINCT base algorithms (best sampling strategy for each)
    seen = set()
    top3_algos = []
    for r in df_res.itertuples():
        if r.algorithm not in seen:
            seen.add(r.algorithm)
            top3_algos.append({"algorithm": r.algorithm, "sampling": r.sampling, "full_f1": float(r.f1), "full_pr_auc": float(r.pr_auc)})
        if len(top3_algos) == 3:
            break

    df_full_pca, df_sub, _ = run_stage2_dr(
        df, feature_cols, X_train_scaled, X_test_scaled, y_train, y_test, top3_algos
    )

    write_results_md(df_res, df_full_pca, df_sub, dataset_info)
    print("\n[DONE] All 30 models + PCA/t-SNE/UMAP experiments + 13 charts completed!")


if __name__ == "__main__":
    main()
