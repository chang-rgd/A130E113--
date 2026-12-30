// 前端靜態網頁邏輯：載入實驗結果 JSON、渲染圖表與排行榜，並支援呼叫 FastAPI 即時預測
let allModels = []; // 儲存 30 種模型完整實驗指標
let samples = [];   // 儲存測試集真實交易樣本（5 盜刷 + 5 正常）

// 13 張實驗視覺化圖表清單（檔名與說明標題）
const CHARTS = [
  ["01_class_distribution.png", "圖 1：信用卡交易類別極端不平衡分佈"],
  ["02_amount_distribution.png", "圖 2：正常 vs 盜刷交易金額分佈 (log1p)"],
  ["03_time_distribution.png", "圖 3：正常 vs 盜刷交易時間分佈"],
  ["04_f1_all_30.png", "圖 4：全部 30 種模型 F1-Score 比較"],
  ["05_top10_f1_prauc.png", "圖 5：Top 10 模型 F1 / PR-AUC / Precision / Recall"],
  ["06_sampling_effect.png", "圖 6：Original vs SMOTE vs ADASYN 平均影響"],
  ["07_confusion_matrix_best.png", "圖 7：最佳模型混淆矩陣"],
  ["08_roc_pr_curves_top5.png", "圖 8：Top 5 模型 ROC 與 Precision-Recall 曲線"],
  ["09_dr_2d_comparison.png", "圖 9：PCA / t-SNE / UMAP 二維投影分佈"],
  ["10_dr_model_comparison.png", "圖 10：降維方法搭配 Top 3 演算法比較"],
  ["11_full_pca_variance_and_perf.png", "圖 11：PCA 解釋變異與全量維度效能曲線"],
  ["12_training_time_comparison.png", "圖 12：全部 30 種模型訓練耗時比較"],
  ["13_feature_importance_best.png", "圖 13：最佳模型前 15 大重要特徵"],
];

// 數值格式化輔助函式（統一顯示至小數點後 4 位）
function fmt(v) { return typeof v === "number" ? v.toFixed(4) : v; }

// 渲染頁面頂部的 KPI 重點卡片
function renderKPIs() {
  if (!allModels.length) return;
  const best = allModels[0]; // results.json 已依 F1-Score 降冪排序
  const bestRoc = allModels.reduce((a, b) => (b.roc_auc > a.roc_auc ? b : a));
  const items = [
    ["總訓練模型數", "30 + DR"],
    ["最佳 F1 模型", `${best.algorithm} (${best.sampling})`],
    ["最佳 F1-Score", fmt(best.f1)],
    ["最佳 PR-AUC", fmt(best.pr_auc)],
    ["最高 ROC-AUC", `${fmt(bestRoc.roc_auc)}`],
  ];
  document.getElementById("kpi-row").innerHTML = items
    .map(([l, v]) => `<div class="kpi"><div class="label">${l}</div><div class="value">${v}</div></div>`)
    .join("");
}

// 依採樣策略篩選並渲染 30 模型排行榜表格
function renderModels(strat = "ALL") {
  const rows = strat === "ALL" ? allModels : allModels.filter(m => m.sampling === strat);
  const tb = document.querySelector("#models-table tbody");
  tb.innerHTML = rows.map((r, i) => `
    <tr>
      <td>${i + 1}</td>
      <td><code>${r.algorithm}</code></td>
      <td>${r.algorithm_zh || ""}</td>
      <td>${r.category || ""}</td>
      <td><span class="tag tag-${r.sampling}">${r.sampling}</span></td>
      <td>${fmt(r.precision)}</td>
      <td>${fmt(r.recall)}</td>
      <td><strong>${fmt(r.f1)}</strong></td>
      <td>${fmt(r.roc_auc)}</td>
      <td>${fmt(r.pr_auc)}</td>
      <td>${Number(r.train_sec).toFixed(2)}s</td>
    </tr>
  `).join("");
}

// 渲染第二階段 PCA / t-SNE / UMAP 降維實驗結果表格
function renderDR(drData) {
  const tb = document.querySelector("#dr-table tbody");
  const rows = (drData.subset_results || []).slice().sort((a, b) =>
    a.dr_method.localeCompare(b.dr_method) || b.f1 - a.f1
  );
  tb.innerHTML = rows.map(r => `
    <tr>
      <td><strong>${r.dr_method}</strong></td>
      <td><code>${r.algorithm}</code></td>
      <td><span class="tag tag-${r.sampling}">${r.sampling}</span></td>
      <td>${r.eval_mode}</td>
      <td>${fmt(r.precision)}</td>
      <td>${fmt(r.recall)}</td>
      <td><strong>${fmt(r.f1)}</strong></td>
      <td>${fmt(r.roc_auc)}</td>
      <td>${fmt(r.pr_auc)}</td>
      <td>${Number(r.dr_sec).toFixed(2)}s</td>
    </tr>
  `).join("");
}

// 渲染 13 張圖表網格（啟用 lazy loading 提升初始載入速度）
function renderCharts() {
  document.getElementById("chart-grid").innerHTML = CHARTS.map(([f, cap]) => `
    <div class="chart-item">
      <img src="charts/${f}" alt="${cap}" loading="lazy" />
      <div class="cap">${cap}</div>
    </div>
  `).join("");
}

// 初始化測試樣本下拉選單與 JSON 預覽框
function setupSamples() {
  const sel = document.getElementById("sample-select");
  const box = document.getElementById("sample-json");
  sel.innerHTML = samples.map((s, idx) =>
    `<option value="${idx}">樣本 ${idx + 1}: ${s.label_name} | $${Number(s.Amount).toFixed(2)}</option>`
  ).join("");
  const show = () => {
    const obj = { ...samples[Number(sel.value)] };
    // 移除真實標籤欄位，僅保留特徵欄位送給預測 API
    delete obj.label_name;
    delete obj.true_class;
    box.value = JSON.stringify(obj, null, 2);
  };
  sel.addEventListener("change", show);
  if (samples.length) show();
}

// 呼叫指定的 FastAPI /predict 端點並顯示即時預測結果
async function runPredict() {
  const base = document.getElementById("api-url").value.trim().replace(/\/+$/, "");
  const threshold = Number(document.getElementById("threshold-input").value);
  const resBox = document.getElementById("predict-result");
  try {
    const features = JSON.parse(document.getElementById("sample-json").value);
    resBox.textContent = "預測中...";
    const resp = await fetch(`${base}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, threshold }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    const data = await resp.json();
    const isFraud = data.prediction === 1;
    resBox.style.color = isFraud ? "#dc2626" : "#059669";
    resBox.textContent = `${isFraud ? "⚠️ 疑似盜刷" : "✅ 正常交易"} ｜ 機率：${(data.fraud_probability * 100).toFixed(2)}% ｜ 模型：${data.model}`;
  } catch (err) {
    resBox.style.color = "#b45309";
    resBox.textContent = `連線失敗：${err.message}（請確認 FastAPI 已啟動於指定網址，例如 uvicorn app_fastapi:app --port 8000）`;
  }
}

// 頁面初始化入口：平行讀取 JSON 資料並綁定所有互動事件
async function init() {
  renderCharts();
  const [mRes, dRes, sRes] = await Promise.all([
    fetch("results.json"),
    fetch("results_dr.json"),
    fetch("sample_transactions.json"),
  ]);
  allModels = await mRes.json();
  const drData = await dRes.json();
  samples = await sRes.json();

  renderKPIs();
  renderModels("ALL");
  renderDR(drData);
  setupSamples();

  // 綁定採樣策略篩選按鈕
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderModels(btn.dataset.strat);
    });
  });
  // 即時更新判定門檻顯示數值
  document.getElementById("threshold-input").addEventListener("input", e => {
    document.getElementById("thresh-val").textContent = Number(e.target.value).toFixed(2);
  });
  // 綁定預測按鈕
  document.getElementById("predict-btn").addEventListener("click", runPredict);
}

init();
