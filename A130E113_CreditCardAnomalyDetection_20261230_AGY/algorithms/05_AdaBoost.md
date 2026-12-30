# 05. AdaBoost（自適應提升 — Ensemble Boosting）

## 演算法原理
AdaBoost（Adaptive Boosting）屬於 **Ensemble Learning（Boosting）** 方法。它依序訓練多個弱分類器（預設為深度 1 的決策樹樁 Decision Stump），每一輪會提高前一輪分錯樣本的權重，迫使後續弱分類器專注修正困難樣本，最後依各弱分類器權重加權投票：

$$H(x) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$$

## 優缺點（信用卡異常偵測）
- **優點**：逐步聚焦難以辨識的盜刷樣本，ROC-AUC 表現通常非常突出。
- **缺點**：對離群值與標籤雜訊敏感；因為是序列式訓練，無法如 Random Forest 般平行加速。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.ensemble import AdaBoostClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return AdaBoostClassifier(
        n_estimators=50,
        learning_rate=0.5,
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
            "algorithm": "AdaBoost",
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
