# 02. Decision Tree（決策樹）

## 演算法原理
Decision Tree 透過資訊增益或 Gini 不純度（Gini Impurity）遞迴尋找最佳特徵與切分門檻，將特徵空間劃分為樹狀規則集合：

$$\text{Gini}(p) = 1 - \sum_{k} p_k^2$$

本專案設定 `max_depth=12` 以限制樹深，避免單棵樹過度記憶訓練集噪音。

## 優缺點（信用卡異常偵測）
- **優點**：能捕捉非線性條件規則、無需特徵縮放、模型規則可視覺化解釋。
- **缺點**：變異數較高（對訓練樣本變動敏感）、在極端不平衡資料下單棵樹容易過擬合少數類樣本。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return DecisionTreeClassifier(max_depth=12, random_state=42)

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
            "algorithm": "DecisionTree",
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
