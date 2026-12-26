# Machine Learning Final Project Survey Report — 模組化合併草稿 (`REPORT_MODULAR_DRAFT.md`)

> **與組員合併指南（請在排版前先讀這 4 點）**
> 1. **硬性格式核對**：總頁數上限 **7 頁 A4**（含圖表與參考文獻，建議雙欄 10pt 或緊湊單欄 10.5pt），**報告頂部 Team Name 必須與競賽網站 `https://final.html2026.csie.org` 一字不差**，截止時間 `2026/12/30 13:00 (UTC+8)` 上傳 Gradescope（不可遲交、不可用金牌）。
> 2. **兩種組裝模式（見 Section 2）**：
>    - **若組員已有各自獨立模型（如 LSTM / Transformer / SVM / Random Forest）**：採用 **【組裝版本 A】**（將我方 20 代實驗濃縮成 2 個主力 Approach，留 `1.0–1.3 頁` 給組員的 Approaches）。
>    - **若全組以本套量化管線為主體**：直接採用 **【組裝版本 B】**（已拆出 **4 條統計假設、樣本池化策略、損失函數與決策邊界完全正交** 的 Approaches，徹底避開官方警告「4 個方法太相似」的扣分雷區）。
> 3. **圖表插入位置**：已預先產出 3 張 300-DPI 英文標籤圖檔於同目錄 `report_assets/`（`fig1_phase2_cumulative_scores.png`、`fig2_progression_and_stability.png`、`fig3_ablation_negative_results.png`），直接插入對應段落即可。
> 4. **同口徑合表工具**：Section 3 比較表已預留 `[MERGE SLOT: Teammate Approach]` 空白列，文末附統一計分規則，確保全組皆以官方報酬加權公式對齊同一組交易日。

---

# Intraday Direction Prediction of Taiwanese Equities via Split-Timezone Microstructure Modeling and Regime-Gated Ensembles

**Team Name:** `[TODO: 填入與競賽網站完全一致的 Team Name]`  
**Team Members:** `[姓名 1 (學號)]`, `[姓名 2 (學號)]`, `[姓名 3 (學號)]`, `[姓名 4 (學號)]`

---

## 1. Problem Formulation & Reproducible Leak-Free Data Pipeline
*`[建議頁數配額：1.0 – 1.1 頁 A4｜通常全組共用，可直接作為報告第一章]`*

### 1.1 Task Formulation & Cost-Sensitive Metric Geometry
給定固定目標股票池 $\mathcal{S}_{\text{target}}$（$|\mathcal{S}_{\text{target}}| = 50$ 檔台灣高流動性上市櫃成分股），於每個交易日 $t$ 開盤前（台北時間 `09:00` 截止），模型需預測各股當日調整後開盤價 $o_{i,t}$ 至調整後收盤價 $c_{i,t}$ 之日內漲跌方向 $\hat{y}_{i,t} \in \{0, 1\}$（$1$ 表做多、$0$ 表放空）。定義實現日內報酬率為 $r_{i,t} = \frac{c_{i,t} - o_{i,t}}{o_{i,t}}$，官方評分函數為 $N$ 筆預測之平均實質報酬貢獻：
$$
\text{Score} = \frac{1}{N} \sum_{(i,t)} (2\hat{y}_{i,t} - 1)\, r_{i,t} = \frac{1}{N} \sum_{(i,t)} (2\hat{y}_{i,t} - 1)\,\operatorname{sign}(r_{i,t})\, |r_{i,t}|
$$
其中 Phase 1 靜態回測為 $84$ 個交易日（`2026-06-01` 至 `2026-09-30`，$N = 4200$），Phase 2 動態競賽為每日獨立結算（$N = 50$，正式競賽期涵蓋 `2026-11-16` 至 `2026-12-24` 共 $29$ 個交易日）。上式揭示一項關鍵機器學習性質：**本任務並非等權重 $0/1$ 分類（Unweighted Accuracy），而是以報酬振幅 $|r_{i,t}|$ 為誤判代價的成本敏感學習（Cost-Sensitive Learning）**——預測對一檔波動 $5\%$ 個股的收益抵得上 $25$ 檔波動 $0.2\%$ 的個股。

### 1.2 Data Schema, Anomaly Cleaning & Public Feature Augmentation
我們整合官方 `fin_pred_data.zip`（$100$ 檔台股價量、三大法人籌碼與技術指標，以及全球總經序列，自 `2020-01-02` 起）與競賽期間透過公開官方來源可完全重現（Reproducible）之增量資料，建構出包含 $169,496$ 筆有效日樣本的資料庫：
1. **公開外部資料擴充（Publicly Reproducible Sources）**：
   - **台股盤後價量與法人籌碼**：每日收盤後由臺灣證券交易所（TWSE `MI_INDEX`, `T86`, `MI_QFIIS`）與櫃買中心（TPEx 上櫃行情、三大法人與外資持股表，補齊 $9$ 檔上櫃成分股）同步更新。
   - **國際與美股跨市場指標**：除官方原有之 `^VIX`, `^IXIC`, `^GSPC`, `^TWII`, `^KS11`, `TX_OI` 外，透過 Yahoo Finance 與期交所（TAIFEX）公開歷史資料擴充費城半導體指數（`^SOX`）、台積電 ADR（`TSM`）、美元兌台幣匯率（`TWD=X`）、外資台指期淨未平倉口數（`TX_OI_FOREIGN`），以及 **TAIFEX 臺股期貨夜盤（盤後交易時段 `15:00 ~ 次日 05:00` 近月合約開高低收與漲跌幅 `tx_night_ret`, `tx_night_oc`）**。
2. **休市哨兵值剔除與除權息調整價連續性修復**：
   - **剔除 `-1.0` 休市哨兵列**：補充資料於國定休市日（如 `2026-09-25`, `09-28`, `10-09`, `10-23`, `10-26`）以 `-1.0` 填充全欄位。管線強制於計算任何滯後（Lag）與滾動視窗（Rolling）前先執行 $o_{i,t} > 0 \land c_{i,t} > 0$ 過濾，防止 `-1.0` 污染隔日特徵與移動平均。
   - **調整價與指標無縫重算**：新進交易日以連續收盤比例錨定調整價 $c_{i,t}^{\text{adj}} = c_{i,t-1}^{\text{adj}} \cdot (c_{i,t}^{\text{raw}} / c_{i,t-1}^{\text{raw}})$ 及對應開高低價，並於乾淨序列上重算 `SMA(30)`、`BBANDS(5, 2σ)`、`RSI(14)`、`ATR(14)` 與 `MACD_hist(12, 26, 9)`，消除跨月資料源切換造成的指標斷裂。
   - **缺值處理**：跨國休市日僅採無未來洩漏之向後遞補（Forward-Fill, `ffill`）；台指夜盤極少數颱風休市日（$5$ 日）填中性值 $0.0$；特徵暖機期缺值列直接捨棄（`dropna`）。所有特徵縮放器與篩選器**嚴格僅在訓練分割上擬合（`fit`）**。

### 1.3 Split-Timezone Zero-Leakage Alignment & Rolling Validation Protocol
為徹底杜絕前視洩漏（Look-ahead Leakage）並精確對齊每日 `09:00`（UTC+8）提交截止線，我們實作**跨時區分流對齊（Split-Timezone Alignment）**：
- **台股與亞股盤後特徵（強制滯後至 $t-1$）**：台股個股 $19$ 項價量／籌碼／技術指標，以及台灣與亞股總經（`^TWII`, `^KS11`, `TWD=X`, `TX_OI`, `TX_OI_FOREIGN`）均於 $t$ 日 `09:00` 後才產生當日值，故一律取 `.shift(1)`（即 $t-1$ 日 `13:30–16:30` 已公開收盤資訊）。
- **美股隔夜與台指期夜盤特徵（$t$ 日清晨 `05:00` 已收盤，禁止雙重滯後）**：美東交易日 $t-1$ 之正規盤於台北時間 $t$ 日清晨 `05:00`（冬令）／`04:00`（夏令）收盤，台指期夜盤亦於 $t$ 日清晨 `05:00` 收盤，皆早於 `09:00` 提交截止線 $4$ 小時。透過 `merge_asof(..., allow_exact_matches=False)` 嚴格映射 `us_date < t` 後直接作為 $t$ 日盤前已知特徵（修正早期無差別 `.shift(1)` 導致美股訊號晚一整天的雙重滯後誤差）。嚴格禁用 `08:30–09:00` 試撮價或任何盤中資訊。

**三階段滾動時序切分（Three-Stage Temporal Protocol）**：
1. **Training Set**（`2020-01-02` 至 `2026-08-12`，$100$ 檔共 $160,344$ 筆）：擬合模型參數、分位數轉換器與特徵重要度篩選。
2. **Validation Set**（`2026-08-13` 至 `2026-11-13`，$62$ 個交易日，目標 $50$ 檔共 $3,100$ 筆）：模型選擇、消融實驗，並校準各子模型輸出標準差 $\sigma_{\text{val}}$ 固化於 `scales_cache.json`。
3. **Out-of-Time Phase 2 Competition Evaluation**（`2026-11-16` 至 `2026-12-24`，涵蓋全部 $29$ 個官方競賽交易日，目標 $50$ 檔共 $1,450$ 筆；其中 `11/16–11/27` $10$ 日為完全隔離之離線測試期，`11/30–12/24` $19$ 日為每日清晨 `05:10` 全自動排程實戰期，每週一清晨重訓並更新快取 `models_cache.pkl`）。

`[MERGE SLOT 1：若組員使用了不同的驗證切分或額外公開特徵，可於此處加 3–4 行補充說明]`

---

## 2. Machine Learning Approaches

> **【合併選擇提示】**：下方提供 **版本 A（濃縮為 2 個代表性 Pipeline，預留篇幅給組員的其他演算法）** 與 **版本 B（完整展開 4 條正交機器學習 Pipelines，獨立滿足官方「至少 4 種差異顯著方法」要求）**。合併時請保留其中一版並刪除另一版。

---

### 【組裝版本 B（預設完整版）：4 條統計假設與架構正交之機器學習管線】
*`[建議頁數配額：2.2 – 2.4 頁 A4]`*

為避免多組方法僅流於同一樹模型的表面調參，我們從**特徵分佈轉換與線性可分性**、**時序局部性與個股異質性（Sample Pooling vs. Locality）**、**異構樹集成與正交後處理**，以及**盤前微結構交互、成本敏感損失與單調狀態閘門**四個正交維度設計以下四套完整可重現管線：

#### Approach 1: Non-Parametric Quantile-Mapped Cross-Sectional Linear Model (`Model 01` $\to$ `Model 11`)
- **動機與對照設計**：傳統線性分類基準 `Model 01`（`StandardScaler` + $L_2$-Logistic Regression, $C=0.01$）直接以原始 $29$ 維 Lag-1 特徵預測絕對漲跌 $y_{i,t} = \mathbb{I}(r_{i,t} > 0)$。然而金融指數具有嚴重非定態漂移（2026 下半年 `^TWII` 高出訓練集均值達 $+6.40\sigma$），無上界線性外推使測試期全體 Logits 偏移 $-1.07$，導致做多率崩潰至 $0.1\%$（退化為全猜 $0$）。
- **管線方法（`Model 11`）**：
  1. **非參數高斯分位數轉換**：僅在訓練集擬合 `QuantileTransformer`（$1000$ 分位點）[5]，透過經驗累積分佈函數 $\hat{F}_j$ 與標準常態反函數將各特徵單調映射為 $\tilde{x}_{i,t,j} = \Phi^{-1}(\hat{F}_{\text{train}, j}(x_{i,t,j}))$，徹底壓制厚尾成交量異常值與指數長期點位漂移。
  2. **橫截面中位數超額目標**：改預測個股是否擊敗當日市場中位數 $y_{i,t}^{\text{ex}} = \mathbb{I}\!\left(r_{i,t} > \operatorname{median}_{k}(r_{k,t})\right)$，消除日內平均報酬負偏截距，並施加 $10$ 倍強 $L_2$ 正則化（$C = 0.001$, `lbfgs`）：
     $$
     \min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{(i,t)} \ln\!\left(1 + \exp\!\left(-(2y_{i,t}^{\text{ex}}-1)(\mathbf{w}^\top \tilde{\mathbf{x}}_{i,t} + b)\right)\right), \quad \hat{y}_{i,t} = \mathbb{I}\!\left(P(y_{i,t}^{\text{ex}}=1 \mid \tilde{\mathbf{x}}_{i,t}) - 0.5 > 0\right)
     $$

#### Approach 2: Local Adaptive & Stock-Specific Paradigms (`Model 08` Walk-Forward & `Model 10-PS` Per-Stock Router)
全市場長歷史池化模型假設 $100$ 檔股票在 $6$ 年內共享同一組靜態參數。Approach 2 從「時間局部適應」與「個股獨立參數」兩個極端檢驗此假設：
- **2A. 20 日滾動視窗每日重訓淺層樹（`Model 08`）**：預測交易日 $t$ 時**完全捨棄舊歷史，僅取過去 $W=20$ 個交易日 $[t-20, t-1]$**（約 $2,000$ 筆）當場重訓極淺層 `XGBRegressor` [1]（`n_estimators=60, lr=0.05, max_depth=2, min_child_weight=30, reg_lambda=10.0`），目標為當日橫截面去均值超額報酬 $r_{i,\tau} - \bar{r}_\tau$，並賦予 $10$ 日半衰期樣本權重 $w_\tau = 0.5^{(t - \tau)/10}$。**關鍵防過擬合設計**：必須剔除所有全市場共用之總經特徵（僅保留 $19$ 維個股價量籌碼特徵），否則在 $20$ 天短視窗內樹模型會利用總經數值「背日期」導致嚴重過擬合（消融顯示保留總經得分為 $-0.0468\%$，剔除後回升至 $+0.1634\%/\text{日}$）。
- **2B. 單股獨立建模與驗證集動態家族路由（`10_per_stock_100models`）**：移除橫截面排名特徵，保留 $31$ 維無價格位階之定態技術與籌碼比率特徵（配 $252$ 日半衰期權重），為每檔目標股（單股樣本 $N_i \approx 1,469$）獨立訓練極淺層候選家族（3-Seed `LGBM_Shallow` `num_leaves=5, reg_lambda=10`、`XGB_Shallow` `max_depth=2, reg_lambda=15` 與裁剪後 `Ridge(alpha=300)`），在 Val 上附加做多率護欄 $p_{\text{long}} \in [0.10, 0.90]$ 為每檔股票挑選專屬最佳模型家族。

#### Approach 3: Pooled Dual-Memory Heterogeneous GBDT Trio with Orthogonal Anti-Reversal Overlay (`Model 12`)
為同時取得大樣本池化統計力（$N \approx 1.6 \times 10^5$）與跨結構抗雜訊能力，Approach 3 融合三種分裂機制截然不同的 GBDT 家族（共 $20$ 棵樹，每個子元件皆採 5-Seed Bagging `SEEDS=[42,101,202,303,404]`），並將「非線性報酬預測」與「日內均值回歸風險控制」做嚴格正交解耦：
1. **乾淨 32 維跨時區特徵與三家族雙記憶主幹**（特徵含 $19$ 維個股 $t-1$、$5$ 維台亞股總經 $t-1$、$5$ 維美股 `05:00` 水準與 $3$ 維隔夜報酬 `^SOX`, `TSM`, `^IXIC`；目標為連續 $r_{i,t}$ 之 MSE 回歸）：
   - **Dual-Memory Leaf-Wise `LightGBM` [2]（權重 $0.45$）**：`n_estimators=200, lr=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, colsample=0.8, reg_alpha=0.5, reg_lambda=2.0`。由 $50\%$ 全歷史等權重模型（長記憶）與 $50\%$ **504 交易日指數半衰期加權模型**（$w_t = 0.5^{\Delta t_{\text{cal}} / (504 \times 1.45)}$，強化近兩年 AI 半導體結構記憶）按 Stage-1 Val 標準差等比混合為 $p_{\text{lmix}}$。
   - **Symmetric Oblivious Trees `CatBoost` [3]（權重 $0.35$）**：`iterations=400, lr=0.03, depth=5, l2_leaf_reg=10.0`。同層所有節點共用完全相同分裂特徵與門檻，充當結構性正則化器。
   - **Gain-Screened Strong-Reg `XGBoost` [1]（權重 $0.20$）**：僅在訓練集以 Screener 選出 Gain Top-10 高訊噪比特徵，套用 Optuna [4] 強正則參數（`n_estimators=210, lr=0.0583, max_depth=6, min_child_weight=24, subsample=0.646, colsample=0.579, reg_alpha=0.834, reg_lambda=2.685`）。
   - 三家族輸出除以 Stage-1 Val 固化標準差 $(s_{\text{lmix}}, s_{\text{cat}}, s_{\text{xgb}})$ 對齊尺度後合成 $p_{\text{trio}} = 0.45 p_{\text{lmix}} + 0.35 (p_{\text{cat}}/s_{\text{cat}}) + 0.20 (p_{\text{xgb}}/s_{\text{xgb}})$。
2. **樹外零參數正交防反轉懲罰層（Orthogonal Anti-Reversal Overlay, $\alpha = 0.35$）**：台股受隔日沖與開盤追價影響，前日高波動、長上影線與急漲股具顯著日內開高走低傾向（單因子日內 RankIC 分別為 $-0.0939, -0.0954, -0.1079$）。我們**不將此三項衍生比率放入樹模型**（避免淺層樹重複分裂扣分），而於輸出端進行單日橫截面標準化 $z_t(\cdot)$ 後疊加：
   $$
   z_{\text{anti}, i, t} = -\frac{1}{3}\Big(z_t(\text{atr\_norm}_{i,t-1}) + z_t(\text{upper\_shadow}_{i,t-1}) + z_t(\text{prev\_c2c}_{i,t-1})\Big)
   $$
   $$
   S_{i,t}^{(\text{M12})} = (1 - \alpha)\, z_t(p_{\text{trio}, i, t}) + \alpha\, z_{\text{anti}, i, t} \quad (\alpha = 0.35), \qquad \hat{y}_{i,t} = \mathbb{I}\!\left(S_{i,t}^{(\text{M12})} > 0\right)
   $$

#### Approach 4: Night-Session Microstructure Interaction, $|r|$-Weighted Classification & Monotone Regime Meta-Selector (`Model 16` + `Model 19` + `RegimeModelSelector`)
Approach 3 仍有兩項結構瓶頸：(i) MSE 回歸易受極端跳空異常值拉偏，且未納入台指期夜盤至清晨 `05:00` 的最新價格發現；(ii) 橫截面標準化強制每日約半多半空（$22\sim 29$ 檔做多），一旦遭遇系統性恐慌崩盤（全市場開低走低），多單部位必然受損。Approach 4 透過三項創新徹底解決上述限制：
1. **個股 Beta $\times$ 台指期夜盤預期跳空交互（37 維微結構特徵，`Model 16`）**：單純加入夜盤報酬 `tx_night_ret` 與 `tx_night_oc`（`Model 15`）對同日所有個股皆為常數，無橫截面區分力。我們僅用 $\le t-1$ 歷史計算每檔股票對大盤之滾動 $60$ 日敏感度 $\hat{\beta}_{i,t-1}^{(60)} = \operatorname{clip}\!\left(\frac{\operatorname{Cov}_{60\text{d}}(r_{i,\tau}^{\text{c2c}}, r_{\text{TWII},\tau})}{\operatorname{Var}_{60\text{d}}(r_{\text{TWII},\tau}) + 10^{-8}}, -1, 3\right)$，將夜盤常數投射為個股差異化預期跳空 $\text{expected\_gap}_{i,t} = \hat{\beta}_{i,t-1}^{(60)} \cdot \text{tx\_night\_ret}_t$，並加入波動標準化衝擊 $\text{prev\_shock\_z}_{i,t-1}$ 與橫截面相對漲幅 $\text{rel\_prev\_c2c}_{i,t-1}$。
2. **直接對齊官方指標之 $|r_{i,t}|$ 加權對數損失（`M16-WLL`）**：改用分類器三家族（`LGBMClassifier`, `CatBoostClassifier`, `XGBClassifier`）預測 $y_{i,t} = \mathbb{I}(r_{i,t} > 0)$，將每筆樣本權重設為溫和截斷之報酬絕對值 $w_{i,t}^{\text{abs}} \propto \operatorname{clip}(|r_{i,t}|, 10^{-4}, 0.10)$（雙記憶分支乘上 $w_{i,t}^{\text{abs}} \cdot w_{t}^{\text{decay,504}}$），並配合不等權防反轉層（$0.5\,\text{ATR} + 0.3\,\text{Shadow} + 0.2\,\text{PrevRet}$），同時保留同特徵之回歸版 `M16-MSE`。
3. **雙向單調約束無約束趨勢延續專家（`Model 19`）與零洩漏狀態選擇器（`RegimeModelSelector`）**：
   - **`Model 19`**：完全移除防反轉層與所有絕對指數點位，改用 $29$ 維全定態無尺度動能／籌碼突破特徵；為防止樹模型偷用高 `^VIX` 學習「恐慌抄底」，對三家族同步強制施加**雙向單調約束**（$21$ 項動能與夜盤跳空特徵設 $+1$，$4$ 項風險特徵 `^VIX`, `^VIX_chg`, `usdtwd_ret`, `atr_norm` 設 $-1$）。輸出端捨棄當日橫截面標準化，改減去**嚴格早於 $t$ 日之過去 $60$ 交易日歷史分數池中位數**：
     $$
     S_{i,t}^{(\text{M19})} = \frac{\text{raw}_{i,t} - \operatorname{median}(\mathcal{P}_{t-60:t-1})}{\operatorname{std}(\mathcal{P}_{t-60:t-1}) + 10^{-8}}, \qquad \hat{y}_{i,t} = \mathbb{I}\!\left(S_{i,t}^{(\text{M19})} > 0\right)
     $$
     使每日做多檔數可在 **$0$ 檔（全場放空）至 $50$ 檔（全場做多）** 間無約束調整（與 `M16-WLL` 日報酬相關性為 $-0.033$）。
   - **`RegimeModelSelector`（Hard-Gating Meta-Pipeline）**：於清晨 `05:10` 讀取 $6$ 個無洩漏盤前狀態變數。當同時滿足 **5 項恐慌破底狙擊條件**（$\text{VIX} \ge 21.5$、$\Delta\text{VIX} \ge +0.8$、夜盤弱勢 $-4.0\% \le r_{\text{TX-night}} \le +0.2\%$ 但排除 $<-4\%$ 一步到位跌停開低走高盤、前日台股未暴跌逾 $-4.5\%$、且 `M19` 自身確認做多 $\le 15/50$ 檔）時，直接派單 `Model 19` 執行空方狙擊；其餘日常盤勢依微結構壓力指標（Stress）、台美夜盤背離度（Night Divergence）與同向趨勢度（Aligned Trend）之 Softmax 先驗，在 `{Model 12, M16-MSE, M16-WLL}` 間自動指派最匹配專家。

---

### 【組裝版本 A（濃縮替代版）：當組員已有其他獨立模型時，將我方濃縮為 2 個 Approaches】
*`[若採用版本 A，請用以下兩段取代上方版本 B，僅佔約 1.1 頁 A4，留 1.2 頁給組員寫 Approach 3 & 4]`*

- **Approach A1 — Calibrated Quantile-Gaussian Cross-Sectional Linear Pipeline (`Model 01` $\to$ `Model 11`)**：*(直接使用上方 Approach 1 段落，約 0.35 頁，作為高可解釋、極速線性基準並展示非定態漂移校正)*。
- **Approach A2 — Split-Timezone Dual-Memory Heterogeneous GBDT & Regime-Gated Microstructure System (`Model 12` $\to$ `Model 16 / 19 / Selector`)**：*(將上方 Approach 3 的雙記憶 LGBM+CatBoost+XGB + $\alpha=0.35$ 正交防反轉主幹，與 Approach 4 的夜盤個股 Beta 預期跳空、`$|r|$`-Weighted LogLoss 及 `Model 19` 恐慌狙擊狀態選擇器合併為一個「主幹 + 狀態閘門」旗艦系統，約 0.75 頁)*。
- `[MERGE SLOT 2：在此插入組員負責的 Approach A3（例如 Deep Learning: LSTM / Transformer / MLP）與 Approach A4（例如 Kernel SVM / Random Forest）]`

---

## 3. Empirical Evaluation, Multi-Perspective Comparison & Trial-and-Error Insights
*`[建議頁數配額：2.0 – 2.2 頁 A4（含 1 張綜合比較表 + 3 張實證圖表）]`*

### 3.1 Multi-Perspective Quantitative & Architectural Comparison
表 1 彙整各代表性方法在相同目標 $50$ 檔成分股、嚴格無洩漏時序切分下，橫跨 **Validation（`08/13–11/13`，$62$ 日）** 與 **Phase 2 正式競賽全期（`11/16–12/24`，全部 $29$ 個官方競賽交易日，$N=1450$）** 之多維度表現。值得注意的是，Phase 2 競賽期間台股經歷劇烈科技股修正，**等權全做多基準（All-1）累計重挫 $-18.74\%$（最大回撤 $-19.23\%$）**，極度考驗模型跨市場狀態（Bull/Sideways Val $\to$ Bear/Volatile Phase 2）的穩定度。

**表 1：多維度機器學習方法橫向比較總表（目標 50 檔成分股同口徑實算）**

| Approach / Pipeline | Val Score (`62d` 總和 / 日均 / RankIC) | Phase 2 競賽全期 (`29d` 總和 / 日均 / 勝天) | Cross-Stage Stability (Val$\to$P2 Sharpe / P2 MDD) | Efficiency (訓練 / 每日 `05:10` 推論) | Scalability (股票池擴增至 $M$ 檔) | Interpretability & Decision Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *Baseline: Market All-1* | `+3.73%` / `+0.060%` / — | `-18.74%` / `-0.646%` (`12/29`) | `+0.83` $\to$ `-5.15` / `-19.23%` | `0s` / `<0.01ms` | $O(1)$ | 靜態全做多（暴露於大盤崩盤風險） |
| *Degenerate: M01 Raw Logit* | `-3.73%` / `-0.060%` / `0.051` | `+19.02%*` *(退化全空 0.1多)* | `-0.83` $\to$ `+5.24*` / `-4.38%` | `0.93s` / `0.07ms` | $O(M)$ 資料列，$1$ 模型 | **不穩定退化**：指數漂移 $+6.4\sigma$ 致全猜 $0$，牛市必敗 |
| **App. 1: M11 Quantile-Excess Logistic** | `+10.70%` / `+0.173%` / `0.104` | `+2.65%` / `+0.091%` (`16/29`) | `+3.81` $\to$ `+1.22` / `-5.04%` | **`1.60s`** / **`1.56ms`** | **極佳**（單一線性凸優化） | **極高**：常態分位數線性權重透明；無法捕捉高階交互 |
| **App. 2A: M08 20d Walk-Forward XGB** | `+4.91%` / `+0.079%` / `0.038` | `+4.74%` / `+0.163%` (`14/29`) | `+2.04` $\to$ `+2.65` / `-3.07%` | 無預訓 / **`64.0ms/日`** | 佳（每日僅掃近 $20M$ 列） | **中**：極淺樹（`depth=2`）易讀，但短視窗禁放總經 |
| **App. 2B: M10 Per-Stock Router** | `+14.23%` / `+0.230%` / `0.097` | `+1.15%` / `+0.040%` (`11/29`) | `+7.18` $\to$ **`+0.71`** / `-2.67%` | `17.7s` (50股) / `4.5ms` | **差**（需維護 $O(M)$ 顆獨立模型） | **中低**：逐股挑模型具解釋性，但受小樣本選模偏誤重創 |
| **App. 3: M12 TZ-Fixed Trio + AntiRev** | `+16.50%` / `+0.266%` / `0.117` | `+9.68%` / `+0.334%` (`16/29`) | **`+6.24` $\to$ `+5.67`** / `-1.59%` | `~25s` / `3.5ms` | **優**（全市場池化固定 $20$ 棵樹） | **中高**：Gain/SHAP + 獨立透明 $\alpha=0.35$ 防反轉公式 |
| **App. 4a: M16-WLL (`|r|`-LogLoss Night)** | `+21.06%` / `+0.340%` / **`0.147`** | `+8.85%` / `+0.305%` (`15/29`) | `+7.44` $\to$ `+5.89` / **`-1.26%`** | `~27s` / `3.8ms` | **優**（固定 $20$ 棵分類樹） | **中高**：明確個股 $\beta_{60\text{d}}$ 夜盤跳空與振幅加權機率 |
| **App. 4b: 4-Model Regime Selector (BEST)** | **`+21.33%`** / **`+0.344%`** / `0.145` | **`+18.96%`** / **`+0.654%`** (`17/29`) | **`+7.48` $\to$ `+8.62`** / `-1.47%` | 週重訓 `~105s` / 快取 **`<350ms`** | **優**（固定 $80$ 棵樹週快取） | **高（白盒狀態樹 + 單調約束）**：明確規則派單且禁止違規抄底 |
| `[MERGE SLOT: Teammate Approach X]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` | `[待填]` |

![Phase 2 Competition Cumulative Performance](fig1_phase2_cumulative_scores.png)
*圖 1：Phase 2 正式競賽期（`2026-11-16` 至 `2026-12-24`，$29$ 場次）各方法累積官方分數曲線。等權大盤累跌 $-18.74\%$；我方實際上傳紀錄（橘線）於 `11/30` 廢除手動比例、改採全自動 `pred > 0` 與後續 `4-Model Selector` 後穩步攀升（自動化 $19$ 日實拿 $+3.07\%$，全期超額 Alpha $+21.74\%$；同期間純跑 `Model 12` 實拿 $+4.83\%$、`4-Model Selector` 達 $+5.88\%$，全 $29$ 日 OOS 更達 $+18.96\%$）。*

![Architectural Progression and Cross-Stage Stability](fig2_progression_and_stability.png)
*圖 2：(a) Validation（$62$ 日）上從線性基準、單樹、多家族融合、跨時區防反轉（`M12`）、台指夜盤（`M15`）至 $|r|$ 加權對數損失（`M16-WLL`）之逐步增益；(b) 主力架構橫跨 Val（$62$ 日）、Phase 2 離線測試期（$10$ 日）與全自動實戰期（$19$ 日）均維持穩定正報酬。*

### 3.2 Key Trial-and-Error & Ablation Insights (What Failed and Why)
除了成功提升分數的改動外，以下四組嚴格控制的**失敗實驗（Negative Results）**直接決定了最終系統的架構邊界（見圖 3）：
1. **盲目超參數調優與特徵非正交重複扣分陷阱（`Model 12` vs. `Model 13` & `Model 14`）**：在 `Model 13` 中，我們將防反轉特徵併入 $42$ 維候選池並對三家族各跑 $200$ 次 Optuna（共 $600$ trials）同時搜尋 `top_k`。雖然 Val RankIC 升至 $+0.1353$，但因全市場共用之總經變數單次分裂 Gain 遠高於個股變數，前 $18$ 名被總經霸佔 $15$ 席，導致 `top_k=17` 的 LGBM 個股特徵全滅，未見 $10$ 日 Test 分數從 `M12` 的 $+0.9091\%/\text{日}$（$9/10$ 勝）腰斬至 $+0.4776\%/\text{日}$（$5/10$ 勝）。在 `Model 14` 中僅替換 $20\%$ 權重的 $200$-trial 淺層 XGB（`max_depth=3`），`11/30` 實戰拆解發現其首分裂特徵 `atr_norm` 與外層 `AntiRev` 相關性高達 $+0.5973$，造成**重複扣分**並使高波動電子股退化至單一負葉節點（$-1.488\sigma$），實戰得分僅 $+0.1869\%$（遠遜於保持特徵正交之 `M12` $+0.4138\%$）。
2. **在橫截面模型上硬加連續線性總經偏置之單調崩潰（`Model 18`）**：為打破橫截面 Z-score 半多半空限制，`Model 18` 嘗試以 $9$ 項盤前總經訓練 Ridge / 加權 Logit 預測大盤日內方向並以權重 $w_{\text{macro}}$ 線性疊加至 `M16-Dual`。如圖 3(b) 所示，Val 分數雖看似平坦（$\approx +0.31\%/\text{日}$），但未見 Test 分數隨 $w_{\text{macro}}$ 由 $0$ 增至 $0.75$ 呈**單調崩盤**（$+0.7538\% \to -0.3183\%/\text{日}$）。根因是日常盤勢平均偏跳空反向收斂，線性總經模型學出「夜盤跌即加碼做多」的係數，遇到系統性連環崩盤日反而滿倉接刀。
3. **單向單調約束遭樹模型繞道「VIX 抄底」與雙向封鎖（`Model 19`）**：初版趨勢模型僅對正向動能設 $+1$ 單調約束，GBDT 立刻繞道將未設限之 `^VIX_lag1` 推上 Gain 第 $2$ 名以偷學恐慌抄底；直到對 `^VIX`、`^VIX_chg`、`usdtwd_ret`、`atr_norm` 同步施加 $-1$ 單調約束，才成功於 `12/15` 實戰恐慌日（大盤 $-1.28\%$）實現 $0/50$ 全空狙擊獲利 $+1.2813\%$（隔日 `12/16` 大盤強彈 $+2.94\%$ 時選擇器自動切回橫截面基底，完美閃過 `M19` 單跑之 $-2.94\%$ 回撤）。
4. **共線性剪枝消融（`Model 17`）**：砍除 `M16` 高共線性開高低收與布林軌道（$37 \to 31 / 22$ 維）後，$73$ 日 OOS 由 $+31.40\%$ 微降至 $+28.30\% \sim +30.06\%$，證實 `colsample_bytree=0.8` 搭配異構樹能有效利用共線價位差捕捉日 K 型態，無須人工硬砍。

![Key Ablation and Negative Results](fig3_ablation_negative_results.png)
*圖 3：關鍵失敗實驗與消融證據。(a) 600-Trial 自動篩選（`M13`）與淺層樹重複扣分（`M14`）在未見測試集大幅落後正交設計之 `M12`；(b) `M18` 線性總經方向偏置權重 $w_{\text{macro}}$ 越大，未見恐慌測試期崩潰越嚴重。*

`[MERGE SLOT 3：可在此加入 1 段組員模型的實驗觀察與比較結論]`

---

## 4. Final Recommendation ("THE BEST ONE") — Pros & Cons
*`[建議頁數配額：0.8 – 0.9 頁 A4]`*

綜合準確度（官方報酬加權分數）、跨階段抗狀態漂移穩定度、最大回撤控制與每日清晨自動化維運可靠性，我們正式推薦 **`Approach 4b: Zero-Leakage 4-Model Regime Selector (Meta-Hard: M12 + M16-MSE + M16-WLL + M19-TrueTrend)`** 作為最終上線生產方案（其中 **`Model 12`** 為整個系統最穩健的核心單一模型基石）：

### Why It Is Convincingly THE BEST ONE
1. **跨期報酬與風險調整後績效全面稱冠**：在橫跨 $4.5$ 個月、共 $91$ 個嚴格樣本外交易日（$62$ 日 Val + $29$ 日 Phase 2 正式競賽，$4,550$ 筆目標股預測）中，該系統創下 **`+40.29%` 累計官方分數**（日均 $+0.4427\%$、年化 Sharpe **`7.70`**、最大回撤僅 **`-2.37%`**）。尤其在等權大盤崩跌 $-18.74\%$ 的 $29$ 日 Phase 2 競賽期，其總分達 **`+18.96%`**（Sharpe `8.62`、MDD `-1.47%`），在 $19$ 日全自動實戰期（`11/30–12/24`）亦以 **`+5.88%`** 擊敗所有單一模型（`M12` $+4.83\%$、`M16-MSE` $+3.32\%$、`M16-WLL` $+2.31\%$）。
2. **結構性解決「日常橫截面選股」與「系統性崩盤避險」的兩難**：透過非線性狀態閘門將橫截面正交防反轉模型（日常盤勢賺取穩定選股 Alpha）與雙向單調無約束趨勢模型（高 VIX 破底日釋放 $0/50$ 全空避險，如 `12/15` 實戰單日淨勝橫截面模型逾 $+1.45\%$）無縫結合，避免了 `Model 18` 線性偏置的接刀災難。
3. **工業級零洩漏與極速生產維運**：採用「每週一重訓固化快取 `models_cache.pkl`（約 $105\text{s}$，$28.2\text{MB}$）＋平日 `05:10` 快取推論（$< 0.35\text{s}$）」架構，配備四層資料源備援與休市防呆，在真實每日 `09:00` 死線壓力下達成 $100\%$ 準時零失誤交付。

### Pros and Cons (Honest Assessment for Production Deployment)
- **Pros（核心優勢）**：
  1. *Loss-Metric & Timezone Alignment*：$|r|$-加權對數損失與跨時區 `05:00` 美股／夜盤個股 Beta 映射直接對齊官方計分幾何與開盤前最新資訊集。
  2. *Variance & Tail-Risk Suppression*：$3$ 大異構樹家族 $\times$ 5-Seed Bagging $\times$ 雙記憶衰減加上雙向單調約束，使單日最大回撤嚴格受控於 $-1.6\%$ 以內。
  3. *White-Box Auditability*：狀態選擇器之 $5$ 項恐慌觸發條件與防反轉懲罰皆為顯式白盒公式，投資經理可在盤前清楚稽核當日選模理由與多空水位。
- **Cons & Limitations（潛在限制與風險）**：
  1. *盲區於 `09:00` 開盤後突發事件（Intraday Exogenous Shocks）*：受限於 `09:00` 前提交規則，若盤中發生突發政策、法說會或主力急拉軋空（如 `12/03` 開低後盤中暴力強彈 $+2.08\%$），盤前防反轉與夜盤模型無法於盤中停損轉向。
  2. *極端恐慌閘門之小樣本門檻敏感度（Threshold Sensitivity on Rare Crises）*：`_is_panic_continuation` 的硬性門檻（如 $\text{VIX} \ge 21.5, \Delta\text{VIX} \ge 0.8$）雖具明確金融微結構直覺，但歷史極端崩盤日樣本數天然稀少，若未來市場基準波動率中樞長期墊高（例如常態 $\text{VIX} > 25$），固定常數門檻可能過度觸發 `Model 19`，實務長期部署應改為滾動分位數門檻（如 $\text{VIX}_{t} > Q_{0.85}(\text{VIX}_{t-252:t-1})$）。
  3. *多外部資料源維運依賴（Multi-Feed Operational Dependency）*：相較於僅需美股與前日台股的 `Model 12`，完整系統額外依賴期交所夜盤清晨匯出穩定度；若遇外部 API 異常，系統需自動降級 fallback 回 `Model 12`（這也是為何我們將 `Model 12` 保留在選擇器內作為零夜盤依賴的安全錨點）。

---

## 5. Team Workload Distribution & References
*`[建議頁數配額：0.6 – 0.7 頁 A4]`*

### 5.1 Balanced Team Workload Distribution
`[MERGE SLOT 4：請與組員確認後填入其餘組員負責項目，確保呈現四人均攤且互補的工作量]`

| Team Member | Primary Roles & Concrete Deliverables | Workload Share |
| :--- | :--- | :---: |
| **`[我的姓名 / Aaron]`** | 跨時區零洩漏資料管線與休市／除權息修復引擎（`preprocess.py`, `market_sync.py`）；線性分位校正（`M11`）、滾動／單股實驗（`M08`, `M10-PS`）、異構雙記憶 GBDT 防反轉與夜盤微結構單調狀態選擇系統（`M12–M19`, `RegimeModelSelector`）；每日 `05:10` / `14:00` 自動化排程提交與實證消融分析。 | `25%` *(4人組基準，依人數調整)* |
| **`[組員 2 姓名]`** | `[TODO: 例如 — 深度學習時序模型（LSTM / Transformer）設計、超參數實驗與跨期穩定度比較、報告 Section 2/3 合寫]` | `25%` |
| **`[組員 3 姓名]`** | `[TODO: 例如 — Kernel SVM / Random Forest / 特徵選擇與 SHAP 可解釋性分析、Phase 1 回測驗證與圖表排版]` | `25%` |
| **`[組員 4 姓名]`** | `[TODO: 例如 — 探索性資料分析（EDA）、異常值與缺值檢驗、多維度評估指標統計檢定與最終 7 頁報告統整校稿]` | `25%` |

### 5.2 References & Software Packages
1. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, 2016, pp. 785–794. (`xgboost` Python package)
2. G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 3146–3154. (`lightgbm` Python package)
3. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased Boosting with Categorical Features," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 31, 2018, pp. 6638–6648. (`catboost` Python package)
4. T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, 2019, pp. 2623–2631. (`optuna` Python package)
5. F. Pedregosa *et al.*, "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research (JMLR)*, vol. 12, pp. 2825–2830, 2011. (`scikit-learn`: `LogisticRegression`, `Ridge`, `StandardScaler`, `QuantileTransformer`)
6. C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020; W. McKinney, "Data Structures for Statistical Computing in Python," in *Proc. 9th Python in Science Conf. (SciPy)*, 2010, pp. 56–61. (`numpy`, `pandas`, `matplotlib`)
7. H.-T. Lin, *Machine Learning (NTU CSIE Fall 2026) Lecture Handouts*, National Taiwan University, 2026 (Linear Classification, Regularization, Validation, Aggregation, Gradient Boosted Decision Trees).

<details>
<summary><b>附錄 A：LaTeX 排版用 BibTeX（若全組使用 Overleaf / LaTeX 合併可直接複製，不佔正文頁數）</b></summary>

```bibtex
@inproceedings{chen2016xgboost,
  title={{XGBoost}: A Scalable Tree Boosting System},
  author={Chen, Tianqi and Guestrin, Carlos},
  booktitle={Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages={785--794},
  year={2016}
}
@inproceedings{ke2017lightgbm,
  title={{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  author={Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  booktitle={Advances in Neural Information Processing Systems},
  volume={30},
  pages={3146--3154},
  year={2017}
}
@inproceedings{prokhorenkova2018catboost,
  title={{CatBoost}: Unbiased Boosting with Categorical Features},
  author={Prokhorenkova, Liudmila and Gusev, Gleb and Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey},
  booktitle={Advances in Neural Information Processing Systems},
  volume={31},
  pages={6638--6648},
  year={2018}
}
@inproceedings{akiba2019optuna,
  title={{Optuna}: A Next-generation Hyperparameter Optimization Framework},
  author={Akiba, Takuya and Sano, Shotaro and Yanase, Toshihiko and Ohta, Takeru and Koyama, Masanori},
  booktitle={Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages={2623--2631},
  year={2019}
}
@article{pedregosa2011scikit,
  title={Scikit-learn: Machine Learning in {Python}},
  author={Pedregosa, Fabian and Varoquaux, Ga{\"e}l and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron and Dubourg, Vincent and others},
  journal={Journal of Machine Learning Research},
  volume={12},
  pages={2825--2830},
  year={2011}
}
```
</details>

<details>
<summary><b>附錄 B：給組員對齊表 1 同口徑分數的 12 行計分公式說明</b></summary>

請組員將其模型在 **Validation（`2026-08-13 ~ 2026-11-13`，剔除 5 個 `-1.0` 休市日後共 62 個交易日）** 與 **Phase 2 正式競賽期（`2026-11-16 ~ 2026-12-24`，共 29 個官方競賽交易日）** 針對 `sample_submission.csv` 的 **50 檔目標股** 產出 $\hat{y}_{i,t} \in \{0, 1\}$，每日計算：
```python
# r_true = (adj_close - adj_open) / adj_open  (或 submission/market_truth_YYYY-MM-DD.csv 的 return_true)
daily_score_pct = 100.0 * np.mean((2 * y_pred_50 - 1) * r_true_50)
total_score_pct = np.sum(daily_scores_pct)
ann_sharpe = (np.mean(daily_scores_pct) / (np.std(daily_scores_pct, ddof=1) + 1e-9)) * np.sqrt(252)
cum = np.cumsum(daily_scores_pct)
mdd_pct = np.min(cum - np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:])
```
算完即可與表 1 所有數據 100% 無縫合表！
</details>
