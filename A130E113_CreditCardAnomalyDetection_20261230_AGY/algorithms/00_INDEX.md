# 信用卡交易異常偵測 — 演算法設計與程式碼索引

- **專案名稱**：`A130E113_CreditCardAnomalyDetection_20261230_AGY`
- **學號**：`A130E113`
- **日期**：`2026-12-30`
- **資料集**：ULB Credit Card Fraud Detection（`creditcard.csv`，284,807 筆交易、30 個數值特徵 `Time`, `V1`–`V28`, `Amount`、標籤 `Class`：0=正常、1=盜刷，共 492 筆盜刷，盜刷率 `0.1727%`；本機由 Google TensorFlow 官方公開鏡像下載驗證）

## 實驗設計總覽

### 第一階段：10 種基本演算法 × 3 種採樣策略 = 30 種模型

| 編號 | 文件 | 演算法 | 類別 | 採樣策略 |
| ---: | :--- | :--- | :--- | :--- |
| 01 | [01_LogisticRegression.md](01_LogisticRegression.md) | Logistic Regression（邏輯迴歸） | 線性模型 | Original / SMOTE / ADASYN |
| 02 | [02_DecisionTree.md](02_DecisionTree.md) | Decision Tree（決策樹） | 樹狀模型 | Original / SMOTE / ADASYN |
| 03 | [03_RandomForest.md](03_RandomForest.md) | Random Forest（隨機森林） | Ensemble（Bagging） | Original / SMOTE / ADASYN |
| 04 | [04_ExtraTrees.md](04_ExtraTrees.md) | Extra Trees（極端隨機樹） | Ensemble（Bagging） | Original / SMOTE / ADASYN |
| 05 | [05_AdaBoost.md](05_AdaBoost.md) | AdaBoost（自適應提升） | Ensemble（Boosting） | Original / SMOTE / ADASYN |
| 06 | [06_HistGradientBoosting.md](06_HistGradientBoosting.md) | HistGradientBoosting（直方圖梯度提升） | Ensemble（Boosting） | Original / SMOTE / ADASYN |
| 07 | [07_LinearSVC.md](07_LinearSVC.md) | LinearSVC + Calibration（線性支援向量機） | 間隔分類器 | Original / SMOTE / ADASYN |
| 08 | [08_GaussianNB.md](08_GaussianNB.md) | Gaussian Naive Bayes（高斯貝氏分類器） | 機率模型 | Original / SMOTE / ADASYN |
| 09 | [09_SGDClassifier.md](09_SGDClassifier.md) | SGDClassifier（隨機梯度下降分類器） | 線性模型 | Original / SMOTE / ADASYN |
| 10 | [10_MLPClassifier.md](10_MLPClassifier.md) | MLPClassifier（多層感知器類神經網路） | 神經網路 | Original / SMOTE / ADASYN |

### 第二階段：採樣與降維方法說明

| 編號 | 文件 | 主題 |
| ---: | :--- | :--- |
| 11 | [11_Resampling_SMOTE_ADASYN.md](11_Resampling_SMOTE_ADASYN.md) | 資料不平衡處理：SMOTE 與 ADASYN 原理與防資料洩漏實作 |
| 12 | [12_DimensionReduction_PCA_tSNE_UMAP.md](12_DimensionReduction_PCA_tSNE_UMAP.md) | 進階降維實驗：PCA、t-SNE、UMAP 搭配前項最佳模型 |

## 評估指標與防資料洩漏原則

由於正常與盜刷樣本比例極端懸殊（約 `578 : 1`），**單純看 Accuracy 沒有意義**（全部猜正常就有 99.83%）。本專案同步計算：

- **Precision（精確率）**：預測為盜刷的交易中，真正盜刷的比例（降低誤報擾民）。
- **Recall（召回率）**：所有真實盜刷中，成功抓到的比例（降低漏抓損失）。
- **F1-Score**：Precision 與 Recall 的調和平均，作為預設模型排序指標。
- **ROC-AUC**：不同門檻下的 TPR 與 FPR 曲線下面積。
- **PR-AUC（Average Precision）**：極端不平衡資料下最具鑑別力的排序指標。

**防資料洩漏（No Data Leakage）規範**：
1. 先以 `Stratified train_test_split(test_size=0.2, random_state=42)` 切分訓練集與測試集。
2. `StandardScaler` 僅在 `X_train` 上執行 `fit_transform()`，測試集僅執行 `transform()`。
3. `SMOTE` / `ADASYN` **僅在 `X_train_scaled` 上執行過採樣**，測試集永遠保持原始不平衡分佈（`0.1727%`）。
4. 降維器（`PCA` / `UMAP`）僅在訓練集上 `fit()`，再對測試集 `transform()`；而 `t-SNE` 因 scikit-learn 無 `transform()` 方法，將於 [12_DimensionReduction_PCA_tSNE_UMAP.md](12_DimensionReduction_PCA_tSNE_UMAP.md) 明確標註其轉導式（transductive）評估限制。
