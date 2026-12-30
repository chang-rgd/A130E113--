# 09. SGDClassifier（隨機梯度下降分類器）

## 演算法原理
SGDClassifier 使用隨機梯度下降（Stochastic Gradient Descent）逐筆更新線性模型參數。本專案指定 `loss='log_loss'`（等效於以 SGD 求解的 L2 正則化 Logistic Regression），能以極低的記憶體消耗處理大型資料集與線上串流資料（`partial_fit`）。

## 優缺點（信用卡異常偵測）
- **優點**：速度極快、支援增量學習、適合高頻率交易串流場景。
- **缺點**：對特徵縮放與學習率敏感；僅能產生線性決策邊界，F1-Score 通常遜於樹狀整合模型。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.linear_model import SGDClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, random_state=42)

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
            "algorithm": "SGDClassifier",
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
