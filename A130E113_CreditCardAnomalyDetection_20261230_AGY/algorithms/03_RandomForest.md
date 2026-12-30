# 03. Random Forest（隨機森林 — Ensemble Bagging）

## 演算法原理
Random Forest 屬於 **Ensemble Learning（整合學習）** 中的 Bagging 方法。它透過自助抽樣（Bootstrap Sampling）訓練多棵決策樹，並在每個節點切分時僅隨機考量部分特徵（`max_features='sqrt'`），最後對所有樹的預測機率取平均：

$$\hat{P}(y=1 \mid x) = \frac{1}{T} \sum_{t=1}^{T} P_t(y=1 \mid x)$$

## 優缺點（信用卡異常偵測）
- **優點**：大幅降低單棵決策樹的變異數、抗雜訊能力強、在表格型信用卡詐欺資料上往往具備頂尖的 Precision、F1 與 PR-AUC。
- **缺點**：訓練與推論成本高於線性模型；模型體積較大（記憶體與硬碟佔用較多）；配合 SMOTE/ADASYN 時訓練資料量接近倍增，耗時會明顯拉長。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        n_jobs=-1,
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
            "algorithm": "RandomForest",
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
