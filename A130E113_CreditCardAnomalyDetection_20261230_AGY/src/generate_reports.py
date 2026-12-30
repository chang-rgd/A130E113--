"""
專案報告自動產生腳本：
讀取 outputs/ 與 models/ 的真實實驗數據與 13 張圖表，產生：
1. PowerPoint 專案成果報告（共 44 頁，16:9 寬螢幕）
2. Word 專案說明報告書（含完整數據表格與嵌入圖表）
專案名稱：A130E113_CreditCardAnomalyDetection_20261230_AGY
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches as DocInches
from docx.shared import Pt as DocPt
from docx.shared import RGBColor as DocRGB
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
CHARTS_DIR = OUT_DIR / "charts"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 統一字型與簡報配色常數（深海藍主色搭配灰白底色）
FONT = "Microsoft JhengHei"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SLATE = RGBColor(0x47, 0x55, 0x69)
LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x05, 0x96, 0x69)
RED = RGBColor(0xDC, 0x26, 0x26)
AMBER = RGBColor(0xD9, 0x77, 0x06)

# 10 種基本演算法的中文名稱、類別與簡報原理摘要對照表
ALGO_INFO = {
    "LogisticRegression": ("邏輯迴歸 (Logistic Regression)", "線性模型", "透過 Sigmoid 函數輸出盜刷機率，L2 正則化 Log-Loss 求解。訓練快、機率校準佳，但僅能學習線性決策邊界。"),
    "DecisionTree": ("決策樹 (Decision Tree)", "樹狀模型", "依 Gini 不純度遞迴切分特徵空間，設定 max_depth=12 避免過度記憶訓練噪音，規則直觀易解釋。"),
    "RandomForest": ("隨機森林 (Random Forest)", "Ensemble (Bagging)", "以 Bootstrap 抽樣與特徵隨機子集建立 100 棵決策樹並平均投票，抗變異數強、在表格型資料表現極為穩定。"),
    "ExtraTrees": ("極端隨機樹 (Extra Trees)", "Ensemble (Bagging)", "除了隨機選特徵外，連切分門檻也隨機抽取再挑最佳值，進一步降低樹間相關性並提升速度與泛化力。"),
    "AdaBoost": ("自適應提升 (AdaBoost)", "Ensemble (Boosting)", "依序訓練弱分類器並提高前一輪誤分類樣本權重，迫使後續模型聚焦困難盜刷樣本，ROC-AUC 通常突出。"),
    "HistGradientBoosting": ("直方圖梯度提升 (HistGradientBoosting)", "Ensemble (Boosting)", "將連續特徵離散化為 255 個直方圖區間進行梯度提升，兼具高速運算與頂尖非線性分類能力。"),
    "LinearSVC": ("線性支援向量機 (LinearSVC)", "間隔分類器", "最大化兩類間線性間隔，外包 CalibratedClassifierCV(cv=3) 以 Platt Scaling 輸出校準後盜刷機率。"),
    "GaussianNB": ("高斯貝氏分類器 (GaussianNB)", "機率模型", "假設特徵條件獨立且服從常態分佈，與經 PCA 處理的 V1–V28 相當契合，訓練極快且 Recall 偏高。"),
    "SGDClassifier": ("隨機梯度下降 (SGDClassifier)", "線性模型", "使用 log_loss 以隨機梯度下降最佳化線性模型，記憶體開銷極低，適合高頻率線上交易串流。"),
    "MLPClassifier": ("多層感知器 (MLPClassifier)", "神經網路", "雙隱藏層 (64, 32) ReLU 前饋神經網路，搭配 early_stopping 防止過擬合，能學習複雜非線性組合。"),
}


# ---------------- PPTX 排版輔助函式 ----------------
def set_run_font(run, size: float, bold=False, color=NAVY, name=FONT):
    """統一設定簡報文字 run 的字型、大小、粗體與顏色。"""
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_bg(slide, color=LIGHT):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, section: str = "", page_no: int = 0):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(11.4), Inches(0.72))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    set_run_font(r, 22, bold=True, color=WHITE)

    if section:
        st = slide.shapes.add_textbox(Inches(9.6), Inches(0.28), Inches(3.2), Inches(0.45))
        sp = st.text_frame.paragraphs[0]
        sp.alignment = PP_ALIGN.RIGHT
        sr = sp.add_run()
        sr.text = section
        set_run_font(sr, 12, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(10.5), Inches(0.32))
    fp = ft.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = "A130E113_CreditCardAnomalyDetection_20261230_AGY ｜ 學號：A130E113 ｜ 2026-12-30"
    set_run_font(fr, 9.5, color=SLATE)

    if page_no > 0:
        pt = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.32))
        pp = pt.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.RIGHT
        pr = pp.add_run()
        pr.text = f"{page_no} / 44"
        set_run_font(pr, 9.5, bold=True, color=BLUE)


def add_bullets(slide, items: list[str], left=0.65, top=1.35, width=12.0, height=5.3, size=15, space_after=10):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = f"▸  {text}"
        set_run_font(r, size, color=NAVY)
    return tb


def add_card(slide, left, top, width, height, title, body, title_color=BLUE, bg_color=WHITE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)

    tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.16), Inches(width - 0.4), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    set_run_font(r0, 14, bold=True, color=title_color)
    p1 = tf.add_paragraph()
    r1 = p1.add_run()
    r1.text = body
    set_run_font(r1, 12.5, color=NAVY)


def add_table(slide, rows_data: list[list[str]], left, top, width, height, font_size=10.5, header_bg=NAVY):
    n_rows = len(rows_data)
    n_cols = len(rows_data[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = header_bg
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx >= 2 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            set_run_font(
                run,
                font_size if r_idx > 0 else max(font_size, 10),
                bold=(r_idx == 0),
                color=WHITE if r_idx == 0 else NAVY,
            )
    return shape


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_pptx(meta: dict, df_30: pd.DataFrame, df_sub: pd.DataFrame, df_pca: pd.DataFrame) -> Path:
    """建立共 44 頁的 PowerPoint 專案成果簡報（含封面、EDA、30 模型、降維實驗與部署說明）。"""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    best = meta["best_model"]
    ds = meta["dataset"]
    page = 0

    def new_slide(title=None, section="", bg=LIGHT):
        nonlocal page
        page += 1
        s = prs.slides.add_slide(blank)
        add_bg(s, bg)
        if title is not None:
            add_header(s, title, section, page)
        return s

    # 1. Cover
    s = new_slide(None, bg=NAVY)
    stripe = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = BLUE
    stripe.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.space_after = Pt(14)
    r = p.add_run()
    r.text = "CREDIT CARD ANOMALY DETECTION"
    set_run_font(r, 14, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
    p = tf.add_paragraph()
    p.space_after = Pt(18)
    r = p.add_run()
    r.text = "信用卡交易異常偵測專案成果報告"
    set_run_font(r, 40, bold=True, color=WHITE)
    p = tf.add_paragraph()
    p.space_after = Pt(10)
    r = p.add_run()
    r.text = "10 種基本演算法 × 3 種採樣策略（30 模型）＋ PCA / t-SNE / UMAP 進階降維比較"
    set_run_font(r, 19, color=RGBColor(0xE2, 0xE8, 0xF0))
    p = tf.add_paragraph()
    p.space_after = Pt(4)
    r = p.add_run()
    r.text = f"專案名稱：A130E113_CreditCardAnomalyDetection_20261230_AGY"
    set_run_font(r, 14, color=RGBColor(0xCB, 0xD5, 0xE1))
    p = tf.add_paragraph()
    r = p.add_run()
    r.text = "學號：A130E113　｜　日期：2026-12-30　｜　工具：scikit-learn / imbalanced-learn / UMAP / Gradio / FastAPI"
    set_run_font(r, 13.5, color=RGBColor(0x94, 0xA3, 0xB8))

    # 2. Agenda
    s = new_slide("報告目錄（Agenda）", "總覽")
    cards = [
        ("01 專案背景與資料探索", "資料集來源、284,807 筆極端不平衡分析、金額與時間分佈 (P.3–P.10)"),
        ("02 採樣策略與防洩漏設計", "SMOTE 與 ADASYN 原理、分層切分與評估指標 (P.9–P.12)"),
        ("03 第一階段：30 模型實驗", "10 種演算法（含 4 種 Ensemble）× 3 策略逐一解析與總排行 (P.13–P.32)"),
        ("04 第二階段：進階降維實驗", "PCA / t-SNE / UMAP 原理、2D 可分性視覺化與效能對比 (P.33–P.39)"),
        ("05 系統實作與部署備份", "Gradio 網站、FastAPI 服務、靜態部署方案、GitHub/GDrive (P.40–P.43)"),
        ("06 結論與未來建議", "門檻調校建議、實務落地與下一步優化方向 (P.44)"),
    ]
    for i, (t, b) in enumerate(cards):
        col, row = i % 2, i // 2
        add_card(s, 0.7 + col * 6.05, 1.45 + row * 1.72, 5.75, 1.42, t, b)

    # 3. Project overview
    s = new_slide("專案背景與核心目標", "背景與目標")
    add_bullets(s, [
        f"針對信用卡交易極端不平衡問題（盜刷僅占 {ds['fraud_rate']:.4f}%），建構可量化比較與即時推論之異常偵測系統。",
        "完成 10 種經典演算法（含 Random Forest、Extra Trees、AdaBoost、HistGradientBoosting 四種 Ensemble Learning）× 3 種採樣策略 = 共 30 種模型。",
        "依第一階段實測成果挑選 Top 3 基礎演算法，搭配 PCA、t-SNE、UMAP 三種降維方法進行進階實驗。",
        "撰寫完整 algorithms/ Markdown 演算法文件、建置 Gradio 互動網站、FastAPI REST API 與可部署靜態網站。",
        f"最佳模型成果：{best['algorithm']} ({best['sampling']}) 取得 F1={best['f1']:.4f}、PR-AUC={best['pr_auc']:.4f}、ROC-AUC={best['roc_auc']:.4f}。",
    ], size=15.5, space_after=14)

    # 4. Environment check
    s = new_slide("開發環境與 Python 套件檢查", "環境建置")
    add_table(s, [
        ["類別", "套件 / 工具", "用途", "本機狀態"],
        ["直譯器", "Python 3.10.6 (.venv)", "獨立隔離虛擬環境", "已建立並啟用"],
        ["資料科學", "numpy / pandas / scipy", "數值運算與資料表處理", "已安裝於 .venv"],
        ["機器學習", "scikit-learn / imbalanced-learn", "10 演算法 / SMOTE / ADASYN / PCA / t-SNE", "已安裝於 .venv"],
        ["非線性降維", "umap-learn", "UMAP 降維與測試集轉換", "已安裝於 .venv"],
        ["視覺化 / 報告", "matplotlib / Pillow / python-pptx / python-docx", "13 張圖表、44 頁 PPT、Word", "已安裝於 .venv"],
        ["網站 / API", "gradio / fastapi / uvicorn / pydantic", "輕量經典 Web 與 REST API", "已安裝於 .venv"],
        ["外部工具", "git / gh / node / Google Drive Desktop", "上傳 / 雲端部署 / 自動同步", "未安裝（附一鍵腳本）"],
    ], 0.65, 1.45, 12.0, 4.9, font_size=11)

    # 5. Dataset intro
    s = new_slide("資料集說明：ULB Credit Card Fraud Detection", "資料探索")
    add_card(s, 0.7, 1.45, 2.75, 1.5, "總交易筆數", f"{ds['n_rows']:,} 筆", BLUE)
    add_card(s, 3.75, 1.45, 2.75, 1.5, "正常交易 (0)", f"{ds['n_normal']:,} 筆", GREEN)
    add_card(s, 6.8, 1.45, 2.75, 1.5, "盜刷交易 (1)", f"{ds['n_fraud']:,} 筆", RED)
    add_card(s, 9.85, 1.45, 2.75, 1.5, "盜刷比例", f"{ds['fraud_rate']:.4f}%", AMBER)
    add_bullets(s, [
        f"特徵數量：{ds['n_features']} 個數值特徵（Time、V1–V28、Amount）與 1 個二元標籤 Class。",
        "隱私保護：V1–V28 已由資料提供者執行 PCA 主成分轉換；Time 與 Amount 維持原始尺度。",
        f"切分方式：分層 80/20 切分 → 訓練集 {ds['n_train']:,} 筆 / 測試集 {ds['n_test']:,} 筆（維持相同盜刷率）。",
        "資料來源：ULB Credit Card Fraud Detection（OpenML API 回傳 502，改自 Google TensorFlow 官方公開鏡像下載並驗證儲存至 data/creditcard.csv）。",
    ], top=3.35, size=14.5, space_after=12)

    # 6. EDA 01
    s = new_slide("EDA：交易類別極端不平衡分佈", "資料探索")
    add_picture_fit(s, CHARTS_DIR / "01_class_distribution.png", 0.7, 1.35, 11.9, 4.7)
    add_bullets(s, ["正常與盜刷比約 578 : 1，若模型全猜正常也有 99.83% 準確率，因此不可依賴 Accuracy 評分。"], top=6.15, size=13.5)

    # 7. EDA 02
    s = new_slide("EDA：正常 vs 盜刷交易金額分佈", "資料探索")
    add_picture_fit(s, CHARTS_DIR / "02_amount_distribution.png", 0.7, 1.35, 11.9, 4.75)
    add_bullets(s, ["經 log1p 轉換後可見正常與盜刷金額皆呈現右偏，但盜刷交易在極低金額與中高額區段分佈特徵略有差異。"], top=6.2, size=13.5)

    # 8. EDA 03
    s = new_slide("EDA：正常 vs 盜刷交易時間分佈", "資料探索")
    add_picture_fit(s, CHARTS_DIR / "03_time_distribution.png", 0.7, 1.35, 11.9, 4.75)
    add_bullets(s, ["正常交易呈現明顯晝夜週期性波峰波谷；盜刷交易在低谷時段仍持續發生，時間具備輔助鑑別訊號。"], top=6.2, size=13.5)

    # 9. Evaluation metrics
    s = new_slide("評估指標設計（為何不用 Accuracy？）", "方法設計")
    add_table(s, [
        ["指標", "定義公式", "金融風控意義"],
        ["Precision（精確率）", "TP / (TP + FP)", "預測為盜刷者中 truly 盜刷比例；越高越不擾民"],
        ["Recall（召回率）", "TP / (TP + FN)", "所有真實盜刷中被抓到的比例；越高損失越少"],
        ["F1-Score", "2 × P × R / (P + R)", "Precision 與 Recall 調和平均；本報告主要排序指標"],
        ["ROC-AUC", "TPR vs FPR 曲線下面積", "衡量各門檻下的整體排序辨識能力"],
        ["PR-AUC (AP)", "Precision vs Recall 曲線下面積", "極端不平衡資料下最具鑑別力的核心排序指標"],
    ], 0.7, 1.55, 11.9, 4.4, font_size=12.5)

    # 10. Anti-leakage pipeline
    s = new_slide("嚴格防資料洩漏實驗流程（Pipeline）", "方法設計")
    steps = [
        ("1. 分層切分", "train_test_split\n80% Train / 20% Test\nstratify=y"),
        ("2. 特徵標準化", "StandardScaler\n僅於 Train fit\nTest 僅 transform"),
        ("3. 過採樣", "SMOTE / ADASYN\n僅於 Train 執行\nTest 維持 0.1727%"),
        ("4. 模型訓練", "10 演算法 × 3 策略\n= 30 種模型\n統一 random_state=42"),
        ("5. 降維與評估", "PCA / UMAP / t-SNE*\n搭配 Top 3 演算法\n多指標量化比較"),
    ]
    for i, (t, b) in enumerate(steps):
        add_card(s, 0.55 + i * 2.48, 2.25, 2.28, 2.4, t, b, title_color=BLUE)
    add_bullets(s, [
        "核心原則：測試集永遠保持真實世界的極端不平衡分佈，避免過採樣洩漏造成虛高指標。",
        "t-SNE 例外標註：因 scikit-learn TSNE 不支援 transform()，子集評估明確標記為轉導式（transductive）。",
    ], top=5.15, size=14)

    # 11. SMOTE
    s = new_slide("不平衡處理（一）：SMOTE 原理與程式", "採樣策略")
    add_card(s, 0.65, 1.45, 5.7, 4.9, "原理說明",
             "Synthetic Minority Over-sampling Technique：\n\n"
             "1. 對每筆盜刷樣本 x_i，搜尋 k=5 個盜刷最近鄰。\n"
             "2. 隨機選取一鄰居 x_zi，在連線上線性插值產生新樣本：\n"
             "   x_new = x_i + λ · (x_zi − x_i),  λ ~ U(0, 1)\n"
             "3. 僅於訓練集將盜刷補齊至與正常交易 1:1。\n\n"
             "優點：避免單純複製導致過擬合。\n"
             "限制：可能跨入正常樣本區間產生誤報雜訊。", BLUE)
    add_card(s, 6.65, 1.45, 6.0, 4.9, "核心 Python 程式碼",
             "from imblearn.over_sampling import SMOTE\n\n"
             "smote = SMOTE(random_state=42)\n"
             "X_train_sm, y_train_sm = smote.fit_resample(\n"
             "    X_train_scaled,\n"
             "    y_train,\n"
             ")\n\n"
             "# 注意：絕對不可對 X_test 執行 fit_resample！\n"
             "model.fit(X_train_sm, y_train_sm)\n"
             "y_pred = model.predict(X_test_scaled)", GREEN)

    # 12. ADASYN
    s = new_slide("不平衡處理（二）：ADASYN 原理與程式", "採樣策略")
    add_card(s, 0.65, 1.45, 5.7, 4.9, "原理說明",
             "Adaptive Synthetic Sampling：\n\n"
             "1. 計算每筆盜刷樣本周圍 k 鄰居中「正常交易的比例」。\n"
             "2. 比例越高（位於困難決策邊界），分配越多合成樣本。\n"
             "3. 讓分類器更集中火力學習模糊邊界區域。\n\n"
             "優點：自適應強化難分類的詐欺模式，常有極佳 ROC-AUC。\n"
             "限制：若存在離群雜訊點，可能過度放大誤報風險。", AMBER)
    add_card(s, 6.65, 1.45, 6.0, 4.9, "核心 Python 程式碼",
             "from imblearn.over_sampling import ADASYN\n\n"
             "adasyn = ADASYN(random_state=42)\n"
             "X_train_ad, y_train_ad = adasyn.fit_resample(\n"
             "    X_train_scaled,\n"
             "    y_train,\n"
             ")\n\n"
             "# 測試集維持原始 0.1727% 分佈評估\n"
             "model.fit(X_train_ad, y_train_ad)\n"
             "y_prob = model.predict_proba(X_test_scaled)[:, 1]", GREEN)

    # 13. Stage 1 overview matrix
    s = new_slide("第一階段總覽：10 種基本演算法矩陣", "30 模型實驗")
    mat = [["#", "演算法", "類別", "採樣策略", "是否為 Ensemble"]]
    for i, key in enumerate(ALGO_INFO.keys(), start=1):
        zh, cat, _ = ALGO_INFO[key]
        mat.append([str(i), zh, cat, "Original / SMOTE / ADASYN", "是" if "Ensemble" in cat else "否"])
    add_table(s, mat, 0.65, 1.45, 12.0, 5.05, font_size=10.5)

    # 14–23. Per-algorithm slides (10 slides)
    for idx, (algo_key, (zh, cat, desc)) in enumerate(ALGO_INFO.items(), start=1):
        s = new_slide(f"演算法 {idx:02d}：{zh}", "30 模型實驗")
        add_card(s, 0.65, 1.45, 12.0, 1.75, f"類別：{cat}　｜　運作機制", desc, BLUE)
        sub_df = df_30[df_30["algorithm"] == algo_key].set_index("sampling")
        tbl_rows = [["採樣策略", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "訓練秒數"]]
        for strat in ["Original", "SMOTE", "ADASYN"]:
            if strat in sub_df.index:
                r = sub_df.loc[strat]
                tbl_rows.append([
                    strat, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                    f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}", f"{r['train_sec']:.2f}s"
                ])
        add_table(s, tbl_rows, 0.65, 3.55, 12.0, 2.05, font_size=12.5)
        best_s = sub_df["f1"].idxmax()
        best_f = sub_df.loc[best_s, "f1"]
        best_r = sub_df.loc[best_s, "recall"]
        sm_r = sub_df.loc["SMOTE", "recall"] if "SMOTE" in sub_df.index else 0
        add_bullets(s, [
            f"此演算法三策略中最佳 F1：{best_s}（F1={best_f:.4f}，Recall={best_r:.4f}）。",
            f"SMOTE 過採樣後 Recall 變化：{sub_df.loc['Original','recall']:.4f} → {sm_r:.4f}。",
        ], top=5.88, size=13.5, space_after=6)

    # 24–25. Full 30 ranking tables
    for part, start_i, end_i in [("第 1–15 名", 0, 15), ("第 16–30 名", 15, 30)]:
        s = new_slide(f"30 模型完整排行榜（{part}，依 F1-Score）", "30 模型實驗")
        rows = [["排名", "演算法", "策略", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "秒數"]]
        for rank in range(start_i, min(end_i, len(df_30))):
            r = df_30.iloc[rank]
            rows.append([
                str(rank + 1), r["algorithm"], r["sampling"],
                f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}",
                f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}", f"{r['train_sec']:.2f}"
            ])
        add_table(s, rows, 0.55, 1.32, 12.2, 5.45, font_size=9.5)

    # 26–32. Charts slides
    chart_slides = [
        ("全部 30 種模型 F1-Score 比較", "04_f1_all_30.png", "Ensemble 樹狀模型搭配 Original 策略穩居前段；SMOTE/ADASYN 在預設門檻 0.5 下誤報偏高。"),
        ("Top 10 模型多指標比較（F1 / PR-AUC / P / R）", "05_top10_f1_prauc.png", "前名模型兼顧高精確率與穩定召回率，PR-AUC 表現明顯優於線性基線。"),
        ("採樣策略平均影響分析（Original vs SMOTE vs ADASYN）", "06_sampling_effect.png", "SMOTE 與 ADASYN 平均顯著拉升 Recall，但在 0.5 門檻下 Precision 與 F1 反而下降，需搭配門檻調校。"),
        (f"最佳模型混淆矩陣：{best['algorithm']} ({best['sampling']})", "07_confusion_matrix_best.png", f"TP={best['tp']}、FN={best['fn']}、FP={best['fp']}、TN={best['tn']:,}，誤報控制極佳。"),
        ("Top 5 模型 ROC 與 Precision-Recall 曲線", "08_roc_pr_curves_top5.png", "極端不平衡資料下，PR 曲線能比 ROC 曲線更敏感地區分模型優劣。"),
        ("全部 30 種模型訓練時間比較", "12_training_time_comparison.png", "過採樣使訓練筆數接近倍增，Random Forest / Extra Trees / MLP 訓練時間顯著上升。"),
        ("最佳模型前 15 大重要特徵", "13_feature_importance_best.png", "V14、V17、V12、V10 等主成分對盜刷辨識貢獻最為顯著（依實測結果）。"),
    ]
    for title, fname, note in chart_slides:
        s = new_slide(title, "結果視覺化")
        p = CHARTS_DIR / fname
        if p.is_file():
            add_picture_fit(s, p, 0.7, 1.3, 11.9, 4.95)
        add_bullets(s, [note], top=6.32, size=12.8)

    # 33. Stage 2 DR overview
    s = new_slide("第二階段進階實驗：降維方法搭配 Top 3 模型", "進階降維")
    top3_list = json.loads((OUT_DIR / "results_dr_combined.json").read_text(encoding="utf-8"))["top3_base_algorithms"]
    add_bullets(s, [
        "選定第一階段表現最佳之 3 種不同演算法：" + "、".join([f"{t['algorithm']} ({t['sampling']})" for t in top3_list]),
        "公平子集基準（20,000 筆：全部 492 筆盜刷 + 19,508 筆正常交易，80/20 分層切分）比較：",
        "   • 無降維 Baseline (30D) vs PCA (2D, 10D) vs t-SNE (2D)* vs UMAP (2D, 10D)",
        "全量資料集 PCA 驗證（284,807 筆）：測試 n_components = 5, 10, 15, 20 之變異保留與 F1 變化。",
        "註：t-SNE (2D)* 因 scikit-learn 不支援 transform()，於子集進行轉導式嵌入後切分對照，明確標記限制。",
    ], size=14.8, space_after=14)

    # 34. PCA theory
    s = new_slide("降維方法（一）：PCA 主成分分析", "進階降維")
    add_card(s, 0.65, 1.5, 5.75, 4.8, "核心原理",
             "線性正交轉換，透過共變異數矩陣特徵分解尋找資料變異量最大的正交軸（主成分）。\n\n"
             "• 最大化投影後的全域變異數\n"
             "• 支援 fit() / transform()，嚴格防資料洩漏\n"
             "• 運算速度極快，可處理 28 萬筆全量資料", BLUE)
    add_card(s, 6.7, 1.5, 5.9, 4.8, "針對 creditcard.csv 的觀察",
             "• 資料集 V1–V28 本身已由原始機構做過 PCA 轉換\n"
             "• 二次 PCA 主要作用為去除低變異主成分與雜訊\n"
             "• 同時縮短樹狀或神經網路模型訓練/推論時間\n\n"
             "實測顯示壓縮至 10–20 維仍能保留大部分資訊。", GREEN)

    # 35. t-SNE & UMAP theory
    s = new_slide("降維方法（二）：t-SNE 與 UMAP", "進階降維")
    add_card(s, 0.65, 1.5, 5.75, 4.8, "t-SNE（t-Distributed SNE）",
             "• 透過高/低維空間相似度分佈（高斯 vs t 分佈）最小化 KL 散度。\n"
             "• 極擅長在 2D 空間突顯局部群集結構。\n"
             "• 缺點：時間複雜度高、scikit-learn 無 transform()，無法直接部署推論新交易。", RED)
    add_card(s, 6.7, 1.5, 5.9, 4.8, "UMAP（Uniform Manifold Approx.）",
             "• 以黎曼幾何與模糊拓撲圖建構低維流形嵌入。\n"
             "• 兼顧局部鄰近與部分全域結構，速度遠快於 t-SNE。\n"
             "• 優點：支援 .transform() 轉換未知測試集，適合真實 ML Pipeline！", GREEN)

    # 36–38. DR charts
    for title, fname, note in [
        ("二維降維投影視覺化比較（PCA vs t-SNE vs UMAP）", "09_dr_2d_comparison.png", "觀察紅點（盜刷）於三種 2D 空間中的群聚分離度。"),
        ("降維方法搭配 Top 3 演算法效能比較", "10_dr_model_comparison.png", "比較 Original 30D、PCA、t-SNE* 與 UMAP 在 F1-Score 與 PR-AUC 的差異。"),
        ("全量資料集 PCA 累積解釋變異與效能曲線", "11_full_pca_variance_and_perf.png", "檢視主成分數量與保留變異比例、模型 F1 之間的權衡。"),
    ]:
        s = new_slide(title, "進階降維")
        add_picture_fit(s, CHARTS_DIR / fname, 0.65, 1.32, 12.0, 4.9)
        add_bullets(s, [note], top=6.32, size=12.8)

    # 39. DR numeric summary table
    s = new_slide("進階降維實驗數值總表（子集 20,000 筆最佳）", "進階降維")
    dr_rows = [["降維方法", "演算法", "策略", "評估模式", "Precision", "Recall", "F1-Score", "PR-AUC"]]
    top_dr = df_sub.sort_values(["dr_method", "f1"], ascending=[True, False]).groupby("dr_method", as_index=False).head(2)
    for r in top_dr.itertuples():
        dr_rows.append([
            r.dr_method, r.algorithm, r.sampling, r.eval_mode,
            f"{r.precision:.4f}", f"{r.recall:.4f}", f"{r.f1:.4f}", f"{r.pr_auc:.4f}"
        ])
    add_table(s, dr_rows, 0.55, 1.35, 12.2, 5.15, font_size=10)

    # 40. Gradio web
    s = new_slide("系統實作（一）：Gradio 互動網站", "系統實作")
    add_bullets(s, [
        "檔案：app_gradio.py（使用經典輕量 gr.Blocks，不引入額外複雜前端框架）。",
        "啟動指令：python app_gradio.py（預設 http://127.0.0.1:7860）。",
        "四大功能分頁：",
        "   1. 即時異常偵測：內建 10 筆真實測試集樣本（5 盜刷 + 5 正常）、可調門檻 Slider、即時輸出機率。",
        "   2. 30 種模型實驗比較：支援 Original / SMOTE / ADASYN 策略篩選與圖表檢視。",
        "   3. 進階降維實驗：展示 PCA / t-SNE / UMAP 實測數據表與 2D 投影比較圖。",
        "   4. 視覺化圖表總覽：整合 EDA、混淆矩陣、ROC/PR 曲線與特徵重要性。",
    ], size=14.5, space_after=10)

    # 41. FastAPI service
    s = new_slide("系統實作（二）：FastAPI REST API 服務", "系統實作")
    add_table(s, [
        ["Method", "Endpoint", "功能說明"],
        ["GET", "/", "專案基本資訊與最佳模型摘要"],
        ["GET", "/health", "健康檢查（確認模型與 Scaler 載入完成）"],
        ["GET", "/meta", "回傳特徵清單、資料集統計與最佳模型中繼資料"],
        ["GET", "/models?sampling=...", "查詢全部 30 種模型結果（可依採樣策略篩選）"],
        ["GET", "/dr_results", "查詢 PCA / t-SNE / UMAP 進階降維結果"],
        ["GET", "/samples", "取得測試集真實樣本 JSON"],
        ["POST", "/predict", "單筆交易即時盜刷機率預測（含 threshold 參數）"],
        ["POST", "/predict_batch", "批次交易預測（上限 1,000 筆）"],
    ], 0.65, 1.45, 12.0, 4.4, font_size=11.5)
    add_bullets(s, ["啟動：uvicorn app_fastapi:app --host 127.0.0.1 --port 8000 ｜ 自動文件：/docs"], top=6.05, size=13.5)

    # 42. Deployment
    s = new_slide("靜態網站部署方案（GitHub Pages / Firebase / Cloudflare）", "部署與備份")
    add_table(s, [
        ["平台", "專案設定檔", "部署指令", "託管能力限制"],
        ["GitHub Pages", "public/ → gh-pages", "scripts/deploy_pages.ps1 -Target github-pages", "僅託管靜態 HTML/JS/CSS"],
        ["Firebase Hosting", "firebase.json / .firebaserc", "scripts/deploy_pages.ps1 -Target firebase", "僅託管靜態（Project ID 需小寫連字號）"],
        ["Cloudflare Pages", "wrangler.toml", "scripts/deploy_pages.ps1 -Target cloudflare", "僅託管靜態 HTML/JS/CSS"],
        ["Cloud Run / HF Spaces", "Dockerfile", "docker build & deploy", "可常駐託管 Python Gradio / FastAPI"],
    ], 0.65, 1.5, 12.0, 3.65, font_size=11)
    add_bullets(s, [
        "本機狀態：目前未安裝 git / node / npx，已備妥 public/ 靜態網站與一鍵部署腳本，安裝登入後即可發布。",
        "專案/Repo 名稱：A130E113_CreditCardAnomalyDetection_20261230_AGY",
    ], top=5.45, size=13.5, space_after=10)

    # 43. GitHub & Google Drive backup
    s = new_slide("GitHub 上傳與 Google Drive 備份機制", "部署與備份")
    add_card(s, 0.65, 1.5, 5.75, 4.6, "GitHub 新 Repository 上傳",
             "目標帳號：https://github.com/chang-rgd\n"
             "目標專案：A130E113_CreditCardAnomalyDetection_20261230_AGY\n\n"
             "已排除檔案（.gitignore）：\n"
             "• .venv/（虛擬環境）\n"
             "• data/creditcard.csv（>100MB 限制）\n\n"
             "執行 scripts\\deploy_github.ps1 即可初始化、提交並建立 Repo 推送。", BLUE)
    add_card(s, 6.7, 1.5, 5.9, 4.6, "Google Drive 備份",
             "執行 scripts\\backup_gdrive.ps1 會自動：\n\n"
             "1. 排除 .venv / 大型原始 CSV / __pycache__\n"
             "2. 將全部程式、algorithms/ Markdown、圖表、PPT、Word 打包至：\n"
             "   backup\\A130E113_CreditCardAnomalyDetection_20261230_AGY_backup.zip\n"
             "3. 自動偵測 G:\\我的雲端硬碟 並同步複製；若未掛載可手動拖曳上傳。", GREEN)

    # 44. Conclusion
    s = new_slide("結論、實務建議與未來展望", "結論")
    add_bullets(s, [
        f"最佳基礎模型：{best['algorithm']} ({best['sampling']})，於真實不平衡測試集達成 F1={best['f1']:.4f}、PR-AUC={best['pr_auc']:.4f}、ROC-AUC={best['roc_auc']:.4f}。",
        "採樣策略關鍵發現：SMOTE 與 ADASYN 顯著提升 Recall，但預設 0.5 門檻會增加 False Positive；實務上應優先調校門檻（Threshold Tuning）以平衡誤報與漏抓成本。",
        "降維關鍵發現：PCA 速度快且無資料洩漏風險；UMAP 具備 .transform() 可部署性且 2D 群聚結構鮮明；t-SNE 僅適合離線視覺化探索。",
        "未來優化方向：導入 Cost-Sensitive Learning（依交易金額加權損失）、時間序列滑動視窗特徵、以及整合 XGBoost / LightGBM / Isolation Forest。",
    ], size=15, space_after=16)

    out_path = REPORTS_DIR / "A130E113_CreditCardAnomalyDetection_20261230_AGY_報告.pptx"
    prs.save(str(out_path))
    print(f"[OK] Saved PPTX ({page} slides): {out_path}")
    return out_path


# ---------------- DOCX 排版輔助函式 ----------------
def set_doc_font(run, size=10.5, bold=False, color=None):
    """統一設定 Word 文字 run 的中英文字型（含 eastAsia 屬性）與樣式。"""
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = DocPt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = DocRGB(*color)


def add_doc_heading(doc: Document, text: str, level: int = 1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_doc_font(r, size=16 if level == 1 else (13 if level == 2 else 11.5), bold=True, color=(0x0F, 0x17, 0x2A))
    return h


def add_doc_para(doc: Document, text: str, size=10.5, bold=False, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = DocPt(space_after)
    r = p.add_run(text)
    set_doc_font(r, size=size, bold=bold)
    return p


def add_doc_table(doc: Document, rows: list[list[str]], font_size=8.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = t.cell(r_i, c_i)
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            set_doc_font(r, size=font_size, bold=(r_i == 0))
    doc.add_paragraph()
    return t


def build_docx(meta: dict, df_30: pd.DataFrame, df_sub: pd.DataFrame, df_pca: pd.DataFrame) -> Path:
    """建立 Word (.docx) 專案說明報告書（涵蓋摘要、環境檢查、圖表、完整表格與部署架構）。"""
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT
    normal_style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal_style.font.size = DocPt(10.5)

    best = meta["best_model"]
    ds = meta["dataset"]

    # Cover
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = DocPt(80)
    r = p_title.add_run("信用卡交易異常偵測專案說明報告書")
    set_doc_font(r, size=24, bold=True, color=(0x0F, 0x17, 0x2A))

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p_sub.add_run("A130E113_CreditCardAnomalyDetection_20261230_AGY")
    set_doc_font(r2, size=14, bold=True, color=(0x1D, 0x4E, 0xD8))

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = DocPt(36)
    r3 = p_meta.add_run(
        f"學號：A130E113\n日期：2026-12-30\n資料集：creditcard.csv（{ds['n_rows']:,} 筆交易，{ds['n_fraud']:,} 筆盜刷）\n"
        f"GitHub：https://github.com/chang-rgd/A130E113_CreditCardAnomalyDetection_20261230_AGY"
    )
    set_doc_font(r3, size=11.5, color=(0x47, 0x55, 0x69))
    doc.add_page_break()

    # Ch 1
    add_doc_heading(doc, "一、專案摘要與目標", 1)
    add_doc_para(doc,
        f"本專案旨在針對高度不平衡之信用卡交易資料（正常 {ds['n_normal']:,} 筆、盜刷 {ds['n_fraud']:,} 筆，盜刷率僅 {ds['fraud_rate']:.4f}%），"
        "建立完整且可重現的異常偵測實驗流程。研究涵蓋："
    )
    for b in [
        "10 種經典機器學習演算法（包含 Random Forest、Extra Trees、AdaBoost、HistGradientBoosting 四種 Ensemble Learning）。",
        "結合 Original、SMOTE、ADASYN 三種採樣策略，共訓練與評估 30 種模型。",
        "依第一階段表現選出 Top 3 基礎演算法，搭配 PCA、t-SNE、UMAP 三種降維方法進行進階實驗。",
        "建立 algorithms/ 演算法 Markdown 文件、requirements.txt 與本機套件檢查紀錄。",
        "建置輕量 Gradio 互動網站、FastAPI REST API 服務與可部署靜態網頁。",
        "產製 44 頁 PPT 專案成果報告與本 Word 專案說明報告書。",
    ]:
        add_doc_para(doc, f"• {b}", space_after=3)

    add_doc_para(doc,
        f"最佳模型結果：{best['algorithm']} ({best['sampling']}) 達成 Precision={best['precision']:.4f}、"
        f"Recall={best['recall']:.4f}、F1-Score={best['f1']:.4f}、ROC-AUC={best['roc_auc']:.4f}、PR-AUC={best['pr_auc']:.4f}。",
        bold=True,
    )

    # Ch 2
    add_doc_heading(doc, "二、開發環境與套件檢查", 1)
    add_doc_para(doc, "本專案於獨立虛擬環境 D:\\A130E113_CreditCardAnomalyDetection_20261230_AGY\\.venv（Python 3.10.6）安裝並執行。")
    add_doc_table(doc, [
        ["套件", "用途", "系統 Python 狀態", "安裝位置"],
        ["numpy / pandas / scipy", "數值與表格資料處理", "未安裝", ".venv"],
        ["scikit-learn", "10 種分類器、PCA、t-SNE、評估指標", "未安裝", ".venv"],
        ["imbalanced-learn", "SMOTE 與 ADASYN 過採樣", "未安裝", ".venv"],
        ["umap-learn", "UMAP 非線性降維", "未安裝", ".venv"],
        ["matplotlib / Pillow", "視覺化圖表輸出", "未安裝", ".venv"],
        ["gradio / fastapi / uvicorn", "互動網站與 REST API 服務", "未安裝", ".venv"],
        ["python-pptx / python-docx", "產製 PPT 與 Word 報告", "未安裝", ".venv"],
    ], font_size=9.5)

    # Ch 3
    add_doc_heading(doc, "三、資料探索與防資料洩漏設計", 1)
    add_doc_para(doc,
        f"資料集為 ULB Credit Card Fraud Detection（OpenML API 當下回傳 502，改自 Google TensorFlow 官方公開鏡像下載），共 {ds['n_rows']:,} 筆、{ds['n_features']} 個數值特徵。"
        f"採分層 80/20 切分（訓練集 {ds['n_train']:,} 筆、測試集 {ds['n_test']:,} 筆），"
        "StandardScaler 與 SMOTE / ADASYN 均嚴格限制僅於訓練集執行，避免資料洩漏。"
    )
    for fname, cap in [
        ("01_class_distribution.png", "圖 1：信用卡交易類別極端不平衡分佈"),
        ("02_amount_distribution.png", "圖 2：正常與盜刷交易金額分佈 (log1p)"),
        ("03_time_distribution.png", "圖 3：正常與盜刷交易時間分佈"),
    ]:
        p = CHARTS_DIR / fname
        if p.is_file():
            doc.add_picture(str(p), width=DocInches(6.0))
            add_doc_para(doc, cap, size=9, bold=True)

    # Ch 4
    add_doc_heading(doc, "四、第一階段實驗：30 種模型完整結果", 1)
    rows30 = [["#", "演算法", "策略", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "秒數"]]
    for i, r in enumerate(df_30.itertuples(), start=1):
        rows30.append([
            str(i), r.algorithm, r.sampling, f"{r.precision:.4f}", f"{r.recall:.4f}",
            f"{r.f1:.4f}", f"{r.roc_auc:.4f}", f"{r.pr_auc:.4f}", f"{r.train_sec:.2f}"
        ])
    add_doc_table(doc, rows30, font_size=8)
    for fname, cap in [
        ("04_f1_all_30.png", "圖 4：全部 30 種模型 F1-Score 完整比較"),
        ("06_sampling_effect.png", "圖 5：Original vs SMOTE vs ADASYN 平均影響"),
        ("07_confusion_matrix_best.png", "圖 6：最佳模型混淆矩陣"),
        ("08_roc_pr_curves_top5.png", "圖 7：Top 5 模型 ROC 與 PR 曲線"),
        ("13_feature_importance_best.png", "圖 8：最佳模型前 15 大重要特徵"),
    ]:
        p = CHARTS_DIR / fname
        if p.is_file():
            doc.add_picture(str(p), width=DocInches(5.8))
            add_doc_para(doc, cap, size=9, bold=True)

    # Ch 5
    add_doc_heading(doc, "五、第二階段實驗：進階降維（PCA / t-SNE / UMAP）", 1)
    add_doc_para(doc,
        "依據第一階段成果挑選 Top 3 基礎演算法，於 20,000 筆分層子集（保留全部 492 筆盜刷 + 19,508 筆正常）"
        "比較無降維 Baseline (30D)、PCA (2D/10D)、t-SNE (2D)* 與 UMAP (2D/10D)，另於全量 284,807 筆驗證 PCA (5/10/15/20D)。"
        "註：t-SNE 因 scikit-learn 不支援 transform()，採轉導式評估並明確標註限制。"
    )
    sub_rows = [["降維方法", "演算法", "策略", "評估模式", "Precision", "Recall", "F1", "PR-AUC"]]
    for r in df_sub.sort_values(["dr_method", "f1"], ascending=[True, False]).itertuples():
        sub_rows.append([
            r.dr_method, r.algorithm, r.sampling, r.eval_mode,
            f"{r.precision:.4f}", f"{r.recall:.4f}", f"{r.f1:.4f}", f"{r.pr_auc:.4f}"
        ])
    add_doc_table(doc, sub_rows, font_size=8)

    add_doc_heading(doc, "全量資料集 PCA 驗證結果", 2)
    pca_rows = [["維度", "累積變異", "演算法", "策略", "Precision", "Recall", "F1", "PR-AUC"]]
    for r in df_pca.sort_values(["n_components", "f1"], ascending=[True, False]).itertuples():
        pca_rows.append([
            str(r.n_components), f"{r.explained_var*100:.2f}%", r.algorithm, r.sampling,
            f"{r.precision:.4f}", f"{r.recall:.4f}", f"{r.f1:.4f}", f"{r.pr_auc:.4f}"
        ])
    add_doc_table(doc, pca_rows, font_size=8)

    for fname, cap in [
        ("09_dr_2d_comparison.png", "圖 9：PCA / t-SNE / UMAP 二維投影分佈比較"),
        ("10_dr_model_comparison.png", "圖 10：降維方法搭配 Top 3 演算法效能比較"),
        ("11_full_pca_variance_and_perf.png", "圖 11：全量 PCA 累積解釋變異與效能曲線"),
    ]:
        p = CHARTS_DIR / fname
        if p.is_file():
            doc.add_picture(str(p), width=DocInches(6.0))
            add_doc_para(doc, cap, size=9, bold=True)

    # Ch 6
    add_doc_heading(doc, "六、網站、API、部署與備份架構", 1)
    add_doc_para(doc, "• Gradio 互動網站（app_gradio.py）：經典 gr.Blocks 四分頁設計，支援即時門檻預測與實驗圖表檢視。")
    add_doc_para(doc, "• FastAPI REST API（app_fastapi.py）：提供 /health、/meta、/models、/dr_results、/samples、/predict、/predict_batch。")
    add_doc_para(doc, "• 靜態網頁部署（public/）：已附 firebase.json、.firebaserc、wrangler.toml 與 scripts/deploy_pages.ps1，支援 GitHub Pages / Firebase Hosting / Cloudflare Pages（註：靜態平台無法常駐 Python，後端可使用 Dockerfile 部署至 Cloud Run / HF Spaces）。")
    add_doc_para(doc, "• GitHub 與 Google Drive 備份：已提供 scripts/deploy_github.ps1 與 scripts/backup_gdrive.ps1（含本機打包壓縮檔 backup/A130E113_CreditCardAnomalyDetection_20261230_AGY_backup.zip）。")

    # Ch 7
    add_doc_heading(doc, "七、結論與實務建議", 1)
    add_doc_para(doc,
        "實驗證實，在極端不平衡的信用卡詐欺偵測任務中，Ensemble Learning 樹狀模型（如 Random Forest、Extra Trees、HistGradientBoosting）"
        "搭配嚴謹防洩漏的評估流程能獲得最佳綜合表現。SMOTE 與 ADASYN 能有效提高盜刷召回率，惟實務上線時須配合門檻調校（Threshold Tuning）"
        "以控制誤報成本。降維分析顯示，PCA 與 UMAP 皆可無洩漏套用於推論管線，其中 UMAP 在二維視覺化分離度具備優勢，而 t-SNE 則適合離線探索分析。"
    )

    out_path = REPORTS_DIR / "A130E113_CreditCardAnomalyDetection_20261230_AGY_專案說明書.docx"
    doc.save(str(out_path))
    print(f"[OK] Saved DOCX: {out_path}")
    return out_path


def main():
    meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    df_30 = pd.read_csv(OUT_DIR / "results_30_models.csv")
    df_sub = pd.read_csv(OUT_DIR / "results_dr_subset.csv")
    df_pca = pd.read_csv(OUT_DIR / "results_dr_full_pca.csv")
    build_pptx(meta, df_30, df_sub, df_pca)
    build_docx(meta, df_30, df_sub, df_pca)


if __name__ == "__main__":
    main()
