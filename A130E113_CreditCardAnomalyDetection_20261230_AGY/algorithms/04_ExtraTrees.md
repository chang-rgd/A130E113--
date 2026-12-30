# 04. Extra Trees（極端隨機樹 — Ensemble Bagging）

## 演算法原理
Extra Trees（Extremely Randomized Trees）同樣屬於 **Ensemble Learning（Bagging）** 家族。與 Random Forest 不同的是，Extra Trees 在每個節點切分時不僅隨機選取特徵子集，連**切分門檻值也隨機抽取**，再從中挑選最佳門檻。

此額外隨機性進一步降低樹與樹之間的相關性，通常能獲得更低的變異數與更快的訓練速度。

## 優缺點（信用卡異常偵測）
- **優點**：訓練速度通常快於 Random Forest、在高度匿名化且已做 PCA 轉換的 `V1`–`V28` 特徵上常展現極高 Precision 與 PR-AUC。
- **缺點**：若資料存在極多無關特徵，隨機切分可能略微增加偏差（Bias）。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return ExtraTreesClassifier(
        n_estimators=100,
        max_depth=18,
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
            "algorithm": "ExtraTrees",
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
