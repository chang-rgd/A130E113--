# 08. Gaussian Naive Bayes（高斯貝氏分類器）

## 演算法原理
Gaussian Naive Bayes 基於貝氏定理，並假設各特徵在給定類別條件下彼此獨立且服從常態（高斯）分佈：

$$P(y \mid x) \propto P(y) \prod_{i=1}^{d} \frac{1}{\sqrt{2\pi\sigma_{y,i}^2}} \exp\left(-\frac{(x_i - \mu_{y,i})^2}{2\sigma_{y,i}^2}\right)$$

因為 `V1`–`V28` 已經過 PCA 主成分轉換（線性正交），與條件獨立假設相當契合。

## 優缺點（信用卡異常偵測）
- **優點**：訓練與推論幾乎瞬間完成、無超參數調整負擔、通常能抓到極高比例的異常交易（高 Recall）。
- **缺點**：極端離群值與偏態特徵會導致後驗機率過度自信，誤報率（False Positive）偏高、Precision 偏低。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.naive_bayes import GaussianNB
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return GaussianNB()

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
            "algorithm": "GaussianNB",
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
