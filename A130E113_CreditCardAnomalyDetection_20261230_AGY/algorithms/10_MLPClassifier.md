# 10. MLPClassifier（多層感知器類神經網路）

## 演算法原理
MLPClassifier（Multi-Layer Perceptron）是經典的前饋式類神經網路（Feedforward Neural Network），透過隱藏層的線性轉換與非線性激活函數（ReLU）學習高階特徵交互關係，並透過反向傳播（Backpropagation）與 Adam 最佳化器最小化交叉熵損失。

本專案採用輕量雙隱藏層架構 `hidden_layer_sizes=(64, 32)`，並啟用 `early_stopping=True` 防止過擬合。

## 優缺點（信用卡異常偵測）
- **優點**：能學習複雜的非線性特徵組合，在標準化後的 `V1`–`V28` 上常取得與 Random Forest 相近的高 F1-Score 與 PR-AUC。
- **缺點**：可解釋性低（黑箱模型）、對特徵標準化高度敏感、訓練時間比線性模型長。

## Python 程式碼（Original / SMOTE / ADASYN）

```python
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=30,
        early_stopping=True,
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
            "algorithm": "MLPClassifier",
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
