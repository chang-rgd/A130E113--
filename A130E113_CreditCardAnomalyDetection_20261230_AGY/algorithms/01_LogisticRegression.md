# 01. Logistic Regression（邏輯迴歸）

## 演算法原理
Logistic Regression 是經典的線性二元分類模型，將輸入特徵的線性組合 $z = w^T x + b$ 透過 Sigmoid 函數映射到 $[0, 1]$ 區間作為盜刷機率：

$$P(y=1 \mid x) = \frac{1}{1 + e^{-(w^T x + b)}}$$

訓練時以 L2 正則化的二元交叉熵（Binary Cross-Entropy / Log-Loss）作為目標函數，透過 `lbfgs` 求解。

## 優缺點（信用卡異常偵測）
- **優點**：訓練速度極快、機率校準自然、可透過權重係數直接解釋各特徵對盜刷的影響。
- **缺點**：僅能學習線性決策邊界，對於非線性複合詐欺行為表達能力有限；搭配 `SMOTE`/`ADASYN` 後預設門檻 `0.5` 容易大幅拉高誤報率（False Positive）。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return LogisticRegression(max_iter=500, random_state=42)

def run_three_strategies(X_train_scaled, y_train, X_test_scaled, y_test):
    samplers = {
        "Original": None,
        "SMOTE": SMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42),
    }
    results = []
    for name, sampler in samplers.items():
        if sampler is not None:
            X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
        else:
            X_res, y_res = X_train_scaled, y_train
        model = build_model()
        model.fit(X_res, y_res)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        results.append({
            "algorithm": "LogisticRegression",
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
> 待 `src/run_all_experiments.py` 執行完成後，完整實測指標將統一輸出至 `outputs/results_30_models.csv` 與 `RESULTS.md`。
