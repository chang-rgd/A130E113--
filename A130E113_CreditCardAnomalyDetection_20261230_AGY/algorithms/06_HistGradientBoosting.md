# 06. HistGradientBoosting（直方圖梯度提升 — Ensemble Boosting）

## 演算法原理
HistGradientBoostingClassifier（受 LightGBM 啟發）是 scikit-learn 內建的高速 **Ensemble Learning（Gradient Boosting）** 模型。它將連續特徵離散化為最多 255 個直方圖區間（Bins），再依負梯度（Pseudo-residuals）逐輪新增決策樹以最小化對數損失函數（Log-Loss）。

## 優缺點（信用卡異常偵測）
- **優點**：在數十萬筆資料上訓練速度遠快於傳統 `GradientBoostingClassifier`，同時維持極佳的非線性擬合與排序能力（PR-AUC 與 F1 通常名列前茅）。
- **缺點**：可解釋性較線性模型與單棵決策樹低；極端不平衡資料下在原始資料訓練偶爾需注意過擬合與 `early_stopping` 設定。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=10,
        learning_rate=0.08,
        random_state=42,
    )

def run_three_strategies(X_train_scaled, y_train, X_test_scaled, y_test):
    samplers = {
        "Original": None,
        "SMOTE": SMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42),
    }
    results = []
    for name, sampler in samplers.items():
        X_res, y_res = sampler.fit_resample(X_train_scaled, y_train) if sampler else (X_train_scaled, y_train)
        model = build_model()
        model.fit(X_res, y_res)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        results.append({
            "algorithm": "HistGradientBoosting",
            "sampling": name,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "pr_auc": average_precision_score(y_test, y_prob),
        })
    return results
```

## 實驗結果紀錄
> 待 `src/run_all_experiments.py` 執行完成後輸出至 `outputs/results_30_models.csv` 與 `RESULTS.md`。
