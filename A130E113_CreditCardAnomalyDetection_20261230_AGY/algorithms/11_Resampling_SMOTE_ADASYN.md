# 11. 不平衡資料處理：SMOTE 與 ADASYN

## 問題背景
信用卡交易異常偵測屬於極端類別不平衡問題：
- 正常交易（`Class = 0`）：284,315 筆（99.8273%）
- 盜刷交易（`Class = 1`）：492 筆（0.1727%）
- 不平衡比約 `578 : 1`

若直接以原始資料訓練，許多分類器會傾向將樣本判為正常，導致 **Recall 偏低（漏抓盜刷）**。

## SMOTE（Synthetic Minority Over-sampling Technique）
在特徵空間中，對每筆少數類樣本 $x_i$，找出其 $k$ 個少數類最近鄰（預設 $k=5$），隨機挑選鄰居 $x_{zi}$ 並在兩點連線上線性插值產生合成樣本：

$$x_{\text{new}} = x_i + \lambda \cdot (x_{zi} - x_i), \quad \lambda \sim U(0, 1)$$

- 優點：避免單純複製少數類導致過度擬合。
- 缺點：可能跨越邊界，在多數類區域中產生雜訊樣本。

## ADASYN（Adaptive Synthetic Sampling）
延伸自 SMOTE，但會依每個少數類樣本周圍**多數類鄰居的密度比例**自動分配合成數量：
- 周圍越多正常交易的「困難邊界盜刷樣本」，產生越多合成樣本。
- 讓分類器更聚焦於模糊且難以區分的決策邊界。

## 嚴格防資料洩漏實作

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, ADASYN

# 1. 先做分層切分（測試集永遠維持原始 0.1727% 分佈）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. 標準化僅在訓練集 fit
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. 僅對訓練集執行過採樣
X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
X_adasyn, y_adasyn = ADASYN(random_state=42).fit_resample(X_train_scaled, y_train)
```

## 預期現象與門檻調校提醒
過採樣將訓練集類別比例拉至 `1:1` 後，模型會明顯提高 **Recall**（與部分模型的 ROC-AUC）；然而在真實測試集（仍為 `0.1727%`）上若繼續沿用預設 `0.5` 判定門檻，誤報（False Positive）會激增而壓低 Precision 與 F1-Score。實務部署時建議搭配 Precision-Recall 曲線進行 **門檻調校（Threshold Tuning）**。
