# 07. LinearSVC + Probability Calibration（線性支援向量機）

## 演算法原理
LinearSVC（Linear Support Vector Classification）尋找一個線性超平面，最大化兩類樣本間的邊界間隔（Margin），並以 Hinge Loss（或 Squared Hinge Loss）進行最佳化。由於 `LinearSVC` 本身不直接輸出機率，本專案外包一層 `CalibratedClassifierCV(method='sigmoid', cv=3)`（Platt Scaling），使其能輸出校準後的盜刷機率以計算 `ROC-AUC` 與 `PR-AUC`。

## 優缺點（信用卡異常偵測）
- **優點**：遠快於 RBF 核心 SVM，非常適合 28 萬筆以上的大樣本數；最大間隔原則具備良好的泛化能力。
- **缺點**：線性決策邊界無法直接捕捉複雜交互作用；外包交叉驗證校準會使訓練時間增加約 3 倍。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    base = LinearSVC(C=1.0, max_iter=2000, random_state=42)
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)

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
            "algorithm": "LinearSVC",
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
