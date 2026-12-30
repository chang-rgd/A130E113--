# 12. 進階實驗：降維方法（PCA、t-SNE、UMAP）搭配最佳基礎模型

## 實驗動機
在完成第一階段 30 種模型評比後，選出 **F1-Score / PR-AUC 表現最佳的前 3 名演算法**，進一步測試先進行降維（Dimension Reduction）是否能：
1. 在視覺化低維空間（2D）中有效分離正常與盜刷群集；
2. 在降低維度、減少冗餘雜訊後，維持或提升分類效能與推論效率。

## 三種降維方法比較

| 方法 | 類型 | 保留特性 | 支援未知測試集 `.transform()` | 主要缺點 |
| :--- | :--- | :--- | :--- | :--- |
| **PCA** | 線性投影 | 最大化全域變異數 | **支援**（嚴格無資料洩漏） | 無法捕捉非線性流形結構 |
| **t-SNE** | 非線性流形（KL 散度） | 強化局部鄰近結構 | **不支援**（scikit-learn） | 計算耗時 $O(N^2)$、無全域距離意義、僅能轉導式評估 |
| **UMAP** | 非線性流形（拓撲模糊集） | 兼顧局部與部分全域結構 | **支援** | 依賴 `n_neighbors`、`min_dist` 超參數，大樣本耗時較長 |

## 兩層次嚴謹實驗設計

1. **公平基準比較（分層子集 20,000 筆：保留全部 492 筆盜刷 + 隨機抽取 19,508 筆正常交易）**
   - 依 80/20 分層切分（16,000 訓練 / 4,000 測試）。
   - 比較 **無降維 (30D)** vs **PCA (2D, 10D)** vs **t-SNE (2D, 轉導式嵌入後切分，明確標註限制)** vs **UMAP (2D, 10D)**。
   - 同時輸出 2D 散佈圖，直觀比較三種降維法對盜刷樣本的可分性。
2. **完整資料集 PCA 驗證（284,807 筆全量）**
   - 測試 `PCA(n_components=5, 10, 15, 20)` 僅在訓練集 `fit`，再對測試集 `transform`，搭配 Top 3 最佳基礎模型評比。

## Python 核心程式碼

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# 1. PCA（僅在訓練集 fit）
pca = PCA(n_components=10, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# 2. UMAP（僅在訓練集 fit，支援 transform 測試集）
reducer_umap = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.1, random_state=42)
X_train_umap = reducer_umap.fit_transform(X_train_scaled)
X_test_umap = reducer_umap.transform(X_test_scaled)

# 3. t-SNE（scikit-learn 無 transform，僅適用於子集視覺化與轉導式對照）
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, init="pca", learning_rate="auto")
X_sub_tsne = tsne.fit_transform(X_sub_scaled)
```

> 注意：`creditcard.csv` 的 `V1`–`V28` 原始本身已由資料提供者執行過 PCA 轉換，因此二次 PCA 的主要效果在於去除低變異主成分並加速模型；而 t-SNE / UMAP 則能測試非線性結構是否能進一步聚集盜刷群落。
