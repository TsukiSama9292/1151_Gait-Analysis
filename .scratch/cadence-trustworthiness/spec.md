# Spec — 高齡者影片步頻量測的可信度

**Feature slug:** cadence-trustworthiness  
**Status:** ready-for-agent  
**Date:** 2026-12-02  
**Branch:** `feat/cadence-trustworthiness`  
**Owner:** 研究者（AI/CV）＋ 臨床評估與研究作業  
**Public deliverable:** 主題式期末報告（PPTX＋PDF，20–27 頁，依主題調整）＋ 8 分鐘口頭報告  
**Internal deliverable:** 本 spec、tickets、canonical result artefacts、deck QA

> **一句話：** 在高齡者影片步頻量測裡，可信度不是「哪個模型最好」，而是「這個模型、這段影片、這個場域，是否落在已知可用的條件內」。TOAGA 的證據支持一個狹窄的可信範圍；融合與 abstention 只在 TOAGA 內做跨相機 transport，外部多模型驗證仍缺可用資料。

---

## Problem Statement

### 從「提案」到「結果」

上一份交付物是「20 頁、8 分鐘的驗證提案」：它說明了問題、方法與三週計畫，但沒有回答委員會真正關心的問題——**這個步頻量測，在什麼條件下可以信？** 提案可以用「未來會做」支撐承諾；期末報告不行。期末報告必須用已經跑完的資料，給出一個可辯護的答案，並且把不能回答的部分說清楚。

目前已經有足夠的證據，但證據的形狀不是「我們的方法贏了」：

- TOAGA 的 394 個 pose CSV 已重新下載並完成全語料 parity 檢查；383 個 clip 可產生步頻，11 個 `no_periodicity`；11 位有 Xsens 參考的高齡者、100 個 unique clips、88 個完整三模型三元組。
- 三個姿態模型的受試者層級 MAE 差距很大：Detectron 1.235、P2 1.311、Median3 1.324、AlphaPose 1.777、OpenPose 9.926 steps/min；但前三名的信賴區間重疊，配對檢定沒有顯著差異。
- 可靠度訊號以點估計通過 G4（Spearman ρ=0.366；within-subject ρ=0.606），但 subject-clustered 95% CI 是 [0.256, 0.488]，跨過 0.30；80% coverage 達不到（retained 58/100，primary 53/100、9 位受試者），G2／S1／S2 都是 `not_estimable`；G3 false-confidence 的分母只有 1，不能拿來宣稱 abstention 有效。
- 35 條件壓力測試已完成：P2 的 MAE 範圍 0.975–4.990；最傷的是 `jitter_4`（4.990）、`window_shift_p1p0`（3.541）、`missing_60`（2.423）；35 個條件中有 12 個的最佳方法改變。
- Health&Gait 只有 AlphaPose、沒有來源 RGB；它的 single-model portability check（archived pilot：MAE 20.9、r=0.23、bias +11.4；41 個 participant×speed units、38/41 units <40 歲）不能測試 fusion／ESS／common-mode，因此**不進 L4 主證據**。
- 共同失效的證據非常薄：88 個完整三元組中只有 1 個 common-mode failure；跨模型最大分歧與最大誤差的 Spearman ρ=0.92（exploratory，需 canonical 重跑），但這只能說「分歧是好用的警告」，不能說「一致就安全」。
- TOAGA 的 88 個完整三元組剛好是 44 top／44 bottom；這讓「完整 scheme 從一個相機視角搬到另一個」成為一週內唯一能真正跑到 P2／ESS／common-mode 的 transport 設計。

### 委員會的五個問題，現在各自是什麼狀態

1. **外部效度**：沒有可用的外部多模型資料集。Health&Gait 只有 AlphaPose，single-model portability 不能測 full scheme；本報告改做 TOAGA 內 cross-camera transport，並提供外部測試協定，**不宣稱 external validation**。
2. **共同失效**：有初步訊號，但 n=1，不能驗證 abstention。這是 negative/weak evidence，不是解法。
3. **方法落地**：P2 已經有完整 LOSO 結果、coverage 曲線與 stress test；結果是「可靠度有訊號，但融合沒有達到 G1」。這是本報告的核心負結果。
4. **時程與範圍**：這次不再承諾新方法或新資料收集；一週內只做「把已有證據整理成可重現的結果與可信度檢查表」。
5. **表達與可重現性**：所有簡報數字必須來自 canonical artefacts 與 manifest；不能再有硬編碼數字、手動截圖或只在 notebook 裡的結果。

### 使用者的真實問題

使用者要在一週內交付一份**完整研究結果**，不是 PoC 進度報告；聽眾不是姿態估計專家；研究貢獻次要，但不能是零。最難的不是再跑一個模型，而是：

- 把「negative/neutral result」說成一個有價值的答案，而不是失敗的自白。
- 讓主題式、8 分鐘的敘事在沒有臨床宣稱的前提下，仍然對高齡者步態量測有實際意義。
- 說清楚「哪些數字可信、哪些不可信、為什麼」，並且不把 exploratory 結果偷渡成 confirmatory 結果。
- 在只有 11 位高齡者、單一資料集、沒有來源影片的限制下，仍然給出可操作但仍誠實的建議。

---

## Solution

### 報告主張

**把「可信度」定義為條件式的 fit-for-use，而不是模型排名。** 一份步頻值只有在以下四件事同時成立時，才值得被報告：

1. **量測條件**落在已知可用的範圍（影片長度／步態週期數、缺失率、時間窗位置、相機位置、姿勢抖動）。
2. **模型選擇**與該條件的證據一致（在此資料中，Detectron 的點估計最好；OpenPose 明顯不可用；前三名在統計上分不出高下）。
3. **品質訊號**沒有亮紅燈（periodicity、event count、cross-model agreement、confidence、missingness）。
4. **場域與族群**與驗證範圍相符（TOAGA 的高齡者、室內直線行走；不能直接搬到年輕人或臨床族群）。

這不是一個新的臨床決策規則，也不是經過前瞻驗證的 score；它是一張**evidence-graded trust checklist**，把「什麼時候可以信」變成可檢查的條件，並把不確定的部分標成 unknown。

### 四層證據

| 層 | 問題 | 資料／分析 | 報告中的角色 |
|---|---|---|---|
| L1 精度基準 | 哪個模型多準？個體與相機條件下差多少？ | TOAGA、11 位受試者、88 個完整三元組、受試者層級 MAE／Bland–Altman／bootstrap | 建立「可達到的精度」與「模型差距」 |
| L2 可靠度與選擇性預測 | 模型知道自己的誤差嗎？80% coverage 可行嗎？ | LOSO ridge、Spearman、calibration bins、coverage–error curve、ESS／common-mode gates | 檢驗「用可靠度決定要不要信」是否成立 |
| L3 敏感度與失效分析 | 哪些擾動會改變步頻與方法排名？多短的影片不能信？三個模型一起錯時偵測得到嗎？ | 35 條件 stress test、window-length／position 分析、cross-model agreement | 找出 first-order failure modes，支撐 checklist |
| L4 跨相機 transport＋外部可測試性 | 完整 scheme 換相機視角還成立嗎？沒有外部多模型資料時怎麼測？ | TOAGA top↔bottom、participant-disjoint、camera-disjoint；external dataset contract＋harness | 界定 cross-camera transport 的邊界；不宣稱 external validation |

### 研究貢獻

1. **一個可重現的高齡者步頻基準**：三個 released pose models、受試者層級聚合、完整三元組、coverage 與 missingness 一起報告；不是只報一個 aggregate MAE。
2. **一個可靠度／選擇性預測的審計**：區分「可靠度能預測誤差」與「可靠度足以支撐 abstention」；後者是 negative result，而這個區分本身就是貢獻。
3. **一個 35 條件的敏感度地圖＋影片長度分析**：指出時間窗、抖動、缺失與影片長度是第一階條件，且方法排名會隨條件改變。
4. **一個跨相機 transport 測試＋外部測試協定**：把 P2 融合、ESS abstention、common-mode flags 在 top／bottom 相機之間做 participant-disjoint、camera-disjoint 的 transport；同時提供 dataset contract 與 harness，讓未來的外部多模型資料集可以直接測試 full scheme。Health&Gait 只留作 single-model portability 的 caution，不冒充 L4。
5. **一張 evidence-graded trust checklist**：把上述結果轉成報告時可用的 gate，並明確標示哪些是 strong／moderate／weak／unknown。

### 不是什麼

- 不是新的 SOTA 融合方法；P2 是檢驗可靠度訊號的探針，不是要部署的產品。
- 不是外部驗證；Health&Gait 只是 single-model portability check，不能測試 full scheme。
- 不是臨床效度研究；沒有診斷、跌倒預測、治療效果或臨床結局。
- 不是「失敗的 PoC」；負結果是研究設計的一部分，報告的價值在於界定可信範圍，而不是掩蓋 P2 沒有贏。

### 聽眾聽完應該能回答

1. 在 TOAGA 這個族群與量測設定下，哪個模型的步頻最可信？大概多準？
2. 什麼條件會讓同一個模型從「可用」變成「不可用」？
3. 為什麼「三個模型都同意」不等於「答案是對的」？
4. 為什麼 Health&Gait 不能測試 full scheme？為什麼 cross-camera transport 不是 external validation？
5. 如果明天要報告一個步頻值，應該先檢查哪幾件事？

---

## Research Questions

### RQ1 — 精度基準

在 TOAGA 的高齡者樣本中，三個 released pose models（AlphaPose、Detectron、OpenPose）與融合方法（Mean3、Median3、confidence-weighted、P2、Oracle）相對於 Xsens 的**受試者層級步頻誤差**有多大？它們的差異在統計上與實務上是否重要？

**子問題：**

- RQ1a：完整三元組（88 clips、11 位受試者）下，各方法的 MAE、bias、LoA、Pearson r、worst-subject MAE 是多少？
- RQ1b：誤差如何隨受試者、相機位置（top／bottom）、行走方向（front／back）、影片長度變化？
- RQ1c：前三名的差距是否超過不確定性？「Detectron 最好」能不能說？

### RQ2 — 可靠度與選擇性預測

用 clip-level 可觀測特徵（cross-model deviation、ankle confidence、missing rate、ACF peak）預測絕對誤差，能不能支撐「什麼時候不要輸出」？

**子問題：**

- RQ2a：LOSO 預測誤差與真實絕對誤差的 Spearman ρ 是多少？overall 與 within-subject 分開看。
- RQ2b：預測的 σ 是否校準？把預測誤差分箱後，實際絕對誤差是否單調上升？
- RQ2c：若以 80% coverage 為目標，實際能保留多少 clips／受試者？選擇性預測的 MAE 是否達到 G2／S1／S2？
- RQ2d：當三個模型都錯時，系統是否還能保持「不輸出」？false-confidence rate 是多少？分母夠不夠？

### RQ3 — 敏感度與失效分析

在可控的 pose-level 擾動下，步頻與方法排名如何改變？哪些條件是 first-order？

**子問題：**

- RQ3a：35 個 stress conditions 下，各方法的 MAE 範圍與排名穩定度如何？哪些條件最傷？
- RQ3b：影片長度與時間窗位置如何影響步頻？最短可用的影片長度是多少？「幾秒」還是「幾個步態週期」才是對的單位？
- RQ3c：跨模型分歧與真實誤差的關係是什麼？common-mode failure 有多少例？agreement 能不能當作 abstention 的依據？

### RQ4 — 跨相機 transport 與外部可測試性

把完整 scheme（P2 融合＋ESS abstention＋common-mode risk flags）在一個相機視角上凍結，搬到另一個相機視角與未參與訓練的受試者；可靠度排序、abstention 行為與步頻誤差是否保留？若沒有可用的外部多模型資料集，這個 scheme 要滿足什麼條件才能被外部測試？

**子問題：**

- RQ4a（T1）：target camera 的 predicted error 與 absolute error 的 Spearman ρ 是否 ≥0.30？用 participant-clustered bootstrap 給 CI。
- RQ4b（T2）：abstention 是否仍能在 80% coverage 運作？實際 coverage、受試者保留與 abstention 原因分布是什麼？
- RQ4c（T3）：cross-camera 的 participant-level MAE 相對 same-camera LOSO 的 ΔMAE 是多少？這是 descriptive，不是 efficacy。
- RQ4d：一個外部資料集至少需要哪些欄位（≥2 個 pose models 或來源影片、reference cadence、participant ID、fps、view）才能測試 full scheme？當只有單一模型時，harness 是否 fail closed、回報 `not_testable` 而不是產生一個假的 transport 數字？

**為什麼不是 Health&Gait：** Health&Gait 只有 AlphaPose JSON 與 silhouette，沒有來源 RGB；單模型 clip 的 ESS 固定為 1，低於 `min_ess=2`，full scheme 會在每個 clip 直接 abstain；cross-model deviation 與 common-mode 也沒有定義。它可以回答「AlphaPose 的步頻在另一個資料集誤差多大」，但不能回答 RQ4 的任何一個子問題。

---

## Pre-specified Gates

這些 gate 在先前實驗設計中已訂定；本報告**不重新選門檻、不因結果調整**。negative／not estimable 都照實報告。

| Gate | 問題 | 門檻 | 目前狀態 | 報告解讀 |
|---|---|---|---|---|
| G1 | P2 在 100% coverage 的受試者層級 MAE | ≤1.20 steps/min | **fail**（1.311） | 融合沒有達到預設精度 |
| G2 | P2 在選擇性操作點的 MAE | ≤1.00 steps/min | **not_estimable**（primary 53/100；retained 58/100） | 80% coverage 達不到，不能估計 |
| G3 | 三模型全錯時的 false-confidence rate | ≤0.10 | **fail**（1.0；n=1） | 唯一合格案例就是 false confidence；樣本不足以宣稱 abstention 有效 |
| G4 | 預測誤差與真實絕對誤差的 Spearman ρ | ≥0.30 | **pass（點估計）**（0.366；95% CI 0.256–0.488） | 可靠度有訊號，但 CI 跨過門檻，屬弱證據；且不等於校準 |
| S1 | P2 選擇性 MAE 達到 Detectron 100% 參考 | ≤0.93 steps/min | **not_estimable** | 同上，coverage 不足 |
| S2 | P2 選擇性 worst-subject MAE | ≤3.00 steps/min | **not_estimable** | 同上，coverage 不足 |

**Transport checks（secondary，不改變 G1–G4）：**

| Check | 問題 | 判定 | 目前狀態 |
|---|---|---|---|
| T1 | target camera 的 reliability ranking 是否保留？ | ρ ≥0.30；lower 95% CI >0 → supported；upper CI <0.30 → not supported；其餘 inconclusive | 待跑（D11） |
| T2 | abstention 是否仍能達到 80% coverage？ | coverage ≥80% 且 ≥8 位受試者 → reached；否則 `not_estimable` | 待跑（D11） |
| T3 | cross-camera 相對 same-camera 的 ΔMAE | participant-clustered median＋95% CI；descriptive，無 pass/fail | 待跑（D11） |

**Overall transport status：** 只有 T1 supported 且 T2 reached 才能說 `transport_supported`；T1 supported 但 T2 not estimable 說 `ranking_only`；T1 not supported 說 `not_supported`；其他說 `inconclusive`。

**報告規則：**

- 不可以把 `not_estimable` 說成 pass 或 fail；要說「無法估計，因為 coverage 不足」。
- 不可以把 G4 pass 說成「可靠度已校準」或「強證據」；G4 只測 ranking，不測 calibration，且 95% CI 跨過 0.30。
- 不可以把 cross-camera transport 說成 external validation；它只測同一個資料集、同一個 reference、同一個 protocol 下的相機視角轉移。
- 不可以把 Health&Gait 的 AlphaPose-only 結果說成 full-scheme transport；single-model 的 ESS=1，fusion 與 common-mode 沒有執行。
- 不可以把 G3 fail 說成「abstention 無效」；要說「唯一合格案例失敗，n=1，證據不足」。
- 不可以把 P2 的 1.311 與 Detectron 的 1.235 說成「Detectron 顯著較好」；配對檢定 p=1.0、10/11 ties，差距常小於不確定性。
- Oracle 1.148 是上限，不是可部署方法；不可放進方法排名或 coverage 曲線的主要比較。

---

## 簡報結構（依主題，不鎖頁數）

**原則：** 先分主題，再決定每個主題需要幾頁。頁數服從內容，不為了湊頁數而加頁，也不為了壓頁數而刪掉必要證據。建議落在 20–27 頁，但**頁數不是驗收條件**；8 分鐘的時間預算才是固定約束。

**頁面標題：** 除首頁與尾頁外，每一頁的標題列直接使用區段名稱（目錄、研究目的、研究動機、研究方法、研究成果與貢獻、研究限制、結論、參考文獻）。同一區段內不另創 claim title；要讓聽眾帶走的一句話放在頁內 takeaway 或圖說，不佔標題。

**總時間：** 8 分鐘目標 7:26，留 34 秒緩衝。時間以「主題區段」分配，不逐一綁定單頁；10 分鐘版本只加細節與停頓，不加新主題。

| 區段 | 目的 | 內容 | 頁數參考 | 時間 |
|---|---|---|---:|---:|
| 1. 首頁 | 建立題目與邊界 | 題目、副標、一句話 thesis、報告者／日期；不設區段標題 | 1 | 5s |
| 2. 目錄 | 讓聽眾知道行進方向 | 七個內容區段（研究目的→參考文獻）與各區段起始頁碼；頁碼由 builder 依最終頁數產生，不硬編碼 | 1 | 5s |
| 3. 研究目的 | 先說要回答什麼 | 核心問題「什麼條件下可信」；RQ1–RQ4（RQ4＝cross-camera transport＋external readiness）；四層證據；交付物是 trust checklist，不是新模型 | 1–2 | 40s |
| 4. 研究動機 | 為什麼這個問題重要 | 步頻的臨床意義與高齡者情境；影像估計的落差；三模型分歧例；現有文獻只報平均精度、不報何時可信 | 2–3 | 70s |
| 5. 研究方法 | 讓結果可被檢驗 | 資料（TOAGA 為主；Health&Gait 只作 single-model portability appendix）；管線；分析單位；四層設計與 gates；reliability／stress／window／agreement／cross-camera transport 方法；external harness 契約 | 4–6 | 95s |
| 6. 研究成果與貢獻 | 回答 RQ1–RQ4，給出貢獻 | RQ1 精度；個體與相機；RQ2 可靠度；coverage；RQ3 stress；window；agreement；RQ4 cross-camera transport；trust checklist | 7–9 | 180s |
| 7. 研究限制 | 界定不能回答的部分 | 11 位高齡者、單一資料集、沒有外部多模型資料集、Health&Gait 只有 AlphaPose 且無 RGB、common-mode n=1、synthetic perturbations、checklist 未前瞻驗證 | 1–2 | 25s |
| 8. 結論 | 帶走的三件事 | 三個 lesson（fusion 不是瓶頸、reliability≠calibration、domain 是第一階條件）；條件式信任；external test protocol；future work | 1 | 20s |
| 9. 參考文獻 | 學術依據與可重現性 | 8–10 個關鍵文獻；provenance（commit、config、artifact hashes）與重跑指令 | 1 | 3s |
| 10. 尾頁 | 結束與 Q&A | 謝謝、Q&A、聯絡方式；不設區段標題，只留一次邊界提醒 | 1 | 3s |

**合計：** 建議 20–27 頁；時間 446 秒（7:26）＋34 秒緩衝。

**視覺：** 每個內容區段至少一張視覺（首頁、目錄、尾頁不強制）；素材類型、必要圖片與隱私規範見下節。

### 各主題的敘事要求

- **研究目的先於研究動機。** 先讓聽眾知道要回答什麼，再用動機說明為什麼值得聽；動機不是文獻回顧。
- **首頁不是議程頁；議程放在目錄。** 首頁只放題目、thesis、報告者與邊界句；目錄只列七個內容區段與起始頁碼，不寫每頁摘要。
- **每一頁的標題只用區段名稱。** 不要在同一頁又放第二個 claim title；頁內需要一句 takeaway 時，用小字或圖說呈現。
- **研究動機的代表 clip 不是挑最誇張的例子。** 選取規則必須寫在 deck data 中：在 88 個完整三元組裡，選 cross-model range 最大、且三個模型都 `ok` 的 clip；同時顯示 Xsens reference。若該 clip 的誤差不是最大，仍然照實顯示，避免 cherry-pick。
- **研究動機要說明「為什麼問題不是模型排名」。** 現有文獻多半報 aggregate MAE；但同一個模型在不同長度、缺失率、時間窗、場域下會變得不一樣。這是 RQ1–RQ4 的動機。
- **研究方法先給分析單位，再給模型細節。** 先說「受試者層級、88 個完整三元組、100 個 clips、participant×speed」，再解釋 reliability／stress／window／agreement／cross-camera transport，最後才說 external harness 的資料契約。
- **成果 RQ1 不能只放 bar chart。** 必須顯示個別受試者的點或 bootstrap CI，讓聽眾看到 11 位受試者的小樣本與重疊。頁內 takeaway 用「前三名幾乎打平」，不是「Detectron 奪冠」。
- **成果 RQ1b 的相機分層是 secondary analysis。** 若 canonical 分層結果的某些 cell n 太小，只報 descriptive，不報推論統計；不要用顏色暗示不存在的顯著性。
- **成果 RQ2 要把「預測」與「校準」分開。** 左圖是 ranking（ρ），右圖是 calibration bins；頁內 takeaway 要說「能預測，但不能保證校準」。
- **成果 coverage 要讓 53% 與 80% 的差距一眼可見。** 不要把 53-clip 的 MAE 0.987 說成「80% coverage 的結果」；它是「實際保留 53% 時」的結果。
- **成果 stress 不要列滿 35 個條件。** 用 family 分組的 dot plot 或 top-8 worst／best；完整表放 speaker notes 或 QA 文件。
- **成果 window 的單位是「步態週期」，不是只有秒數。** 先說 event detector 需要 ≥4 stride intervals，再說 empirical curve；避免把 8 秒講成普適門檻。
- **成果 agreement 要承認證據薄。** 頁內 takeaway 是「偵測不到」，不是「我們解決了 common-mode」；n=1 要大字標出。
- **成果 transport 要區分「相機視角轉移」與「外部驗證」。** 主圖是 same-camera vs cross-camera 的 paired dumbbell；頁內 takeaway 是「在 TOAGA 內，完整 scheme 對相機視角是否 transport」，不是「模型在外院可用」。
- **研究限制要把「沒有外部多模型資料」說清楚。** Health&Gait 只有 AlphaPose、沒有 RGB；single-model portability 不能測 fusion／ESS／common-mode。這不是附註，而是 L4 的邊界。
- **trust checklist 不要做成 10 列小字表。** 只放 6 個 first-order 條件；其他條件（jitter、fps、calibration）放 speaker notes，並在 QA 文件中說明。
- **研究限制與結論不再引入新數字。** 用來說「所以呢」，不是新的結果頁。
- **參考文獻不影響節奏。** 幾秒帶過，完整書目在 references 文件與 speaker notes；provenance 可與參考文獻同頁。
- **尾頁不要放新資訊。** 只留謝謝、Q&A、聯絡方式與一次邊界提醒；尾頁不設區段標題。

---

## 視覺素材與原始資料圖片

**原則：** 視覺素材是證據，不是裝飾。每一個內容區段（研究目的、研究動機、研究方法、研究成果與貢獻、研究限制、結論、參考文獻）至少要有一張視覺；首頁、目錄、尾頁不強制。沒有合適視覺的區段，表示內容還沒想清楚。圖片必須能回答「這是什麼、從哪裡來、代表什麼」，不能只是填滿版面。

### 允許的四類素材

| 類型 | 內容 | 產生方式 | 隱私 |
|---|---|---|---|
| A. Canonical 資料圖 | MAE dot plot、Bland–Altman、calibration、coverage、stress heatmap、window curve、agreement scatter、transport dumbbell | 由 `ReportData`／canonical artefacts 產生 | 只含 aggregate，安全 |
| B. 原始資料結構圖 | 資料夾樹、CSV 欄位表頭、JSON schema、manifest 範例 | 由模板產生；數值用 synthetic 或 redacted | 不含 participant row，安全 |
| C. Synthetic 姿態示意圖 | skeleton／pose overlay、事件標記、window 切割 | 由 `tests/gait_fixtures.py` 的 synthetic pose 產生 | 非真人，安全 |
| D. 已發表文獻圖 | TOAGA／Health&Gait 論文中的相機設定或流程圖 | 需確認授權（CC BY 等）並標註來源 | 需 privacy review |

### 禁止

- 真實參與者影片、frames、臉部、可識別背景、個別真實 skeleton、pose dumps、participant identifiers。
- 從網路隨意下載的 stock photo、裝飾性圖片、AI 生成的人體影像（可能被誤認為真實參與者）。
- 沒有來源、沒有授權、沒有 alt text 的圖片。

### 各區段必要視覺

| 區段 | 必要視覺 | 類型 | 說明 |
|---|---|---|---|
| 首頁 | 相機視角示意圖（sagittal／frontal） | B 或 C | 只畫攝影機、地面、行走方向；不畫真人 |
| 目錄 | 無（保持乾淨） | — | 目錄不需要圖片 |
| 研究目的 | 四層證據 L1–L4 流程圖 | B | 說明四層如何回答 RQ |
| 研究動機 | 三模型分歧圖＋synthetic skeleton | A＋C | 先看到「同一個動作、不同答案」，再看到資料長什麼樣子 |
| 研究方法 | 管線圖＋原始資料結構截圖＋pose schema＋transport harness 圖 | B＋C | 「原始資料圖片」在此：資料夾樹、CSV 表頭、synthetic 幾行；transport harness 圖說明 input contract 與 fail-closed；不貼真人影片 |
| 研究成果與貢獻 | 每個 RQ 至少一張圖：MAE dot plot、per-subject、calibration、coverage、stress、window、agreement、transport dumbbell、checklist | A | 圖表由 canonical artefacts 產生；每張有 n、單位、來源 |
| 研究限制 | dataset readiness matrix（TOAGA／Health&Gait／future external）＋coverage／missingness 圖 | A＋B | 說明哪個資料集能測 full scheme、哪個只能測 single-model；不另做新分析 |
| 結論 | trust checklist 圖示 | B | 六個條件與 action，不是新數據 |
| 參考文獻 | provenance／manifest 截圖 | B | commit、config hash、artifact hash；可 redact 路徑 |
| 尾頁 | 無（保持乾淨） | — | 只留謝謝與 Q&A |

### 圖說與 alt text

- 每張圖都要有：編號、一句話圖說、資料來源、n、單位；synthetic 圖要標「illustrative，非參與者資料」。
- 每張圖都要有 alt text；alt text 要描述趨勢與關鍵數字，不是「一張圖」。
- 圖表與文字的比例：資料頁的視覺至少占 40% 面積；首頁、目錄、尾頁不受此限。不要用圖片當背景或浮水印。
- 原始資料結構圖要顯示「欄位」與「時間戳」，但數值要 synthetic；不可貼出真實 participant row。
- 圖表若同時出現在文字與圖片，數字必須一致；以 `deck_numbers.json` 為準。

### 素材登記與 QA

- 建立 `visual_assets.json`：每個素材的 id、區段、類型、來源、授權、SHA256、alt text、是否 synthetic。
- Deck builder 只讀 `visual_assets.json`；找不到素材、授權不明、或 alt text 為空，builder fail。
- QA 檢查：每個內容區段至少一張視覺（首頁、目錄、尾頁不強制）、檔案存在、解析度足夠、圖說有來源、無可識別影像、synthetic 圖有標示。

---

## User Stories

### 聽眾／委員會

1. 作為一位非姿態估計專家的審查委員，我希望在開場 1 分鐘內看到目錄，並知道這份報告要回答什麼，以便判斷後面的數字是否相關。
2. 作為一位審查委員，我希望看到「哪個模型多準」不是靠一個總平均，而是有受試者層級與不確定性，以便判斷結果是否被少數案例拉動。
3. 作為一位審查委員，我希望知道 11 位受試者、88 個完整三元組的限制，以便正確解讀 MAE 與 CI。
4. 作為一位審查委員，我希望 negative result 被如實標示，而不是被包裝成「接近成功」，以便信任報告的完整性。
5. 作為一位審查委員，我希望知道 P2 沒有達到 G1、G2 無法估計、G3 只有 n=1、G4 的 CI 跨過門檻，以便判斷研究貢獻到底在哪裡。
6. 作為一位審查委員，我希望看到「什麼條件下不可信」的具體例子，以便把研究結果轉成實務判斷。
7. 作為一位臨床／研究夥伴，我希望報告不要出現診斷、跌倒預測或治療建議的字眼，以便避免超出資料能支持的範圍。
8. 作為一位臨床／研究夥伴，我希望知道步頻的單位、聚合方式與參考系統，以便與其他量測比較。
9. 作為一位臨床／研究夥伴，我希望看到「相機位置、影片長度、缺失率」對結果的影響，以便在收集資料時避開已知的 failure modes。
10. 作為一位臨床／研究夥伴，我希望知道這份研究沒有臨床結局、沒有前瞻驗證，以便不會過度解讀。

### 報告者

11. 作為報告者，我希望每一頁都標示所屬區段（首頁與尾頁除外），以便 8 分鐘內觀眾知道現在在哪裡。
12. 作為報告者，我希望數字只從 canonical artefacts 生成，以便排練時不會因為投影片與結果不一致而臨時改稿。
13. 作為報告者，我希望有一份逐頁講稿與時間表，以便在 8 分鐘內完成且留緩衝。
14. 作為報告者，我希望知道哪些區段可以壓縮、哪些不能，以便現場時間不足時仍保住主線。
15. 作為報告者，我希望 Q&A 有預先準備的短答與邊界句，以便被問到「為什麼 cross-camera transport 不是 external validation」「為什麼 Health&Gait 不能測 full scheme」時不會防禦或過度承諾。
16. 作為報告者，我希望簡報在 375px 手機預覽、768px 平板、1024px 與 1440px 投影時都不溢出，以便遠端或現場都能讀。
17. 作為報告者，我希望圖表有單位、座標軸與文字摘要，以便非專家也能理解。
18. 作為報告者，我希望 quality flags 不只靠顏色，以便色盲觀眾與黑白列印仍可讀。

### 研究者／重現者

19. 作為一位研究者，我希望每個 canonical 結果都有 run manifest（commit、config hash、input hash、uv.lock hash），以便從 committed state 重跑。
20. 作為一位研究者，我希望 window-length、camera-stratified、agreement、cross-camera transport 這些新分析都在 `src/` 有 typed interface 與測試，以便不是只有一次性的 notebook。
21. 作為一位研究者，我希望 exploratory 結果與 canonical 結果在檔名、manifest 與簡報標記上清楚分開，以便不會誤用。
22. 作為一位研究者，我希望 cross-camera transport 使用 frozen TOAGA config，不調參；Health&Gait 只作 single-model portability appendix，不冒充 full-scheme transport。
23. 作為一位研究者，我希望 transport 分析以 participant 為 cluster、以 participant-level MAE 做 paired comparison；Health&Gait appendix 才用 participant×speed，不可用 clip-level n 膨脹信心。
24. 作為一位研究者，我希望 external harness 在只有單一模型時 fail closed、回報 `not_testable`，以便未來的資料集不會被誤用來宣稱 full-scheme validation。
25. 作為一位研究者，我希望壓力測試的 35 個條件與 ranking policy 是可重跑的，以便審查者能檢查「top method changes 12/35」是怎麼算的。
26. 作為一位研究者，我希望 deck 的數字有 automated audit，以便最後一刻改結果時不會漏改某頁。
27. 作為一位研究者，我希望 PDF 與 PPTX 都由同一份資料生成，以便投影片與書面報告一致。
28. 作為一位研究者，我希望 final commit 的 `git_dirty=false`，以便報告的 commit hash 真的對應到跑出來的結果。
29. 作為一位研究者，我希望有一張 dataset readiness matrix，列出每個資料集能測哪些 component、不能測哪些，以便審查者一眼看出 external validation 的缺口。

### 資料治理／未來維護

29. 作為資料治理者，我希望 repo 與簡報都不含原始影片、frames、pose dumps、participant identifiers 或個別 skeleton，以便符合隱私邊界。
30. 作為未來維護者，我希望 archived proposal 與新的 final report 清楚分開，以便不會把舊的 12 張 ticket 或舊 deck 當成目前承諾。
31. 作為未來維護者，我希望 checklist 的每一條都標示 evidence grade 與來源，以便新增資料時知道哪一條需要重驗。
32. 作為未來維護者，我希望「不做什麼」寫在 spec 裡，以便下一個迭代不會不小心把 cadence 結果延伸成臨床宣稱。

### 視覺與隱私

33. 作為一位非專家聽眾，我希望在研究方法看到原始資料的結構與 synthetic 範例，以便知道步頻是從什麼資料算出來的。
34. 作為一位非專家聽眾，我希望每個主題至少有一張圖，以便不用讀完文字也能抓到重點。
35. 作為隱私審查者，我希望所有圖片都是 aggregate、synthetic 或已授權的公開圖，以便簡報不會暴露參與者。

---

## Implementation Decisions

### D1. 研究定位：trustworthiness study，不是 fusion paper

**決策：** 報告的主標題與敘事以「可信度」為核心，P2 只作為檢驗可靠度訊號的探針。貢獻寫成「benchmark＋reliability audit＋failure map＋cross-camera transport＋external test protocol＋checklist」，不寫成「new fusion method」。

**理由：** P2 沒有達到 G1，且與 Detectron 的差異不顯著；若把 P2 當主角，報告會變成一個失敗的方法論文。把重點移到「什麼條件下可信」，負結果反而變成有價值的證據。

**不可做：** 不用「our method outperforms」當標題；不把 Oracle 放進方法排名；不把 Median3／P2 的點估計差距說成 significant；不把 cross-camera transport 說成 external validation。

### D2. 分析單位與聚合

**決策：**

- 精度比較使用 **complete-case unique clip**：同一 clip 必須三個模型都 `ok`，共 88 clips、11 位受試者。這是為了公平比較模型，不讓某個模型因缺值而取得不同 clip 集合。
- 受試者層級 cadence＝該受試者所有 accepted clips 的 median；MAE 是 11 位受試者絕對誤差的中位數／平均數（依現有 evaluation 定義），並用 participant-level bootstrap 給 CI。
- Coverage／failure 分析使用 100 個 unique clips；不可把 88-clip 的結果說成 100-clip 的 coverage。
- Cross-camera transport 的 primary unit 是 participant-level MAE（11 位受試者）；clip-level 只用於 coverage／ESS／common-mode 的描述。Bootstrap 以 participant 為 cluster，不可用 clip-level n 膨脹信心。
- Health&Gait 只作 single-model portability appendix，使用 participant×speed 為單位；不可用 clip-level n 假裝 participant-level n，也不可把它當成 full-scheme transport。

**理由：** TOAGA 的 reference 是 subject-level；若用 clip-level 比較，會把同一位受試者的多個 clips 當成獨立樣本，膨脹 n 與信心。Health&Gait 的 reference 也是 participant-level，且每個 speed 最多 4 clips。

### D3. Canonical vs exploratory 的分界

**決策：**

- **Canonical**：由 committed `src/` code 產生、有 manifest、`git_dirty=false`、config／input hash 完整；可以作為簡報的最終數字。
- **Exploratory**：ad hoc、archived、或沒有 manifest 的結果；只能引導設計，不能作為最終數字。若簡報真的需要，必須標示 `exploratory`，並在 limitation 說明。
- 本 spec 要求把 window-length、camera-stratified、agreement、cross-camera transport 四項從 exploratory 升級為 canonical；Health&Gait 只作 optional appendix，不列入 Must。若某項來不及，簡報**刪掉該 panel 或 downgrade 成 limitation**，不可把 exploratory 數字當 canonical 使用。

**理由：** 目前 `stress_pose.json`、`internal.json`、`reliability.json`、`fusion.json`、`pipeline_parity.json` 已是 canonical；window sweep、camera breakdown、agreement 仍是 exploratory/archived，cross-camera transport 尚未跑，Health&Gait pilot 是 archived。這一條是研究誠信的紅線。

### D4. 精度基準與不確定性

**決策：**

- 主表列出 8 個方法（AlphaPose、OpenPose、Detectron、Mean3、Median3、Confidence-weighted、P2、Oracle），但 Oracle 以「upper bound」獨立標示，不參與排名。
- 每個方法報 MAE、bootstrap 95% CI、Pearson r、bias、LoA、worst-subject MAE、n subjects／clips。
- 前三名的比較用 paired subject-level test（Wilcoxon）與 head-to-head wins／ties／losses；報告 p 值與「10/11 ties」這類事實，不用「significant」一詞過度包裝。
- 圖表以 dot plot＋CI 為主，bar chart 為輔；不要只放 bar chart 讓小差距看起來很大。

**理由：** 11 位受試者的 CI 很寬；MAE 1.235 vs 1.311 vs 1.324 的差距小於不確定性。報告要讓觀眾看到這一點，而不是用排名製造假精確。

### D5. 相機與方向的分層分析（新 canonical）

**決策：**

- 在 complete-case clips 上，按 camera position（top／bottom）與 walking direction（front／back）分層，計算每個模型的受試者層級 MAE（每位受試者在該 cell 內先取 clip median）與 subject-clustered bootstrap CI；clip-level n 只作描述，不用來膨脹信心。若某個 cell 的受試者數少於 2，只報 descriptive，不報推論；canonical 產出要求四個 cell 都可估計。
- 報告相機分層時，必須同時報每個 cell 的 n（clips／subjects），不可只報 MAE。
- 這個主題是 secondary analysis，不改變 G1–G4；它的角色是解釋「為什麼同一個模型在不同設定下差很多」，不是新的 confirmatory claim。

**理由：** 現有的 exploratory camera breakdown 顯示 AlphaPose／OpenPose 對 top/bottom 的方向不一致，但尚未 canonical。這個主題能支撐 checklist 的「report camera position」條目；D11 的 transport 使用同一組 camera labels，但 D5 只做 descriptive，不可把 D5 的 exploratory 分層當成 transport 結果。

### D6. 可靠度模型（frozen）

**決策：**

- 沿用現有 LOSO ridge reliability model 與四個特徵（cross-model deviation、ankle confidence mean、missing rate、ACF peak）；不新增特徵、不調 alpha、不改 fold。Cross-camera transport 的 ridge 只在 source camera 的 training participants 上 fit；target camera 不參與 standardization 或 threshold。
- 報告 overall Spearman、within-subject Spearman、subject-clustered CI；G4 只測 ranking，不測 calibration。
- Calibration 以 5 bins 呈現 predicted σ 與實際 absolute error 的中位數／IQR；若 bin 內 n 太小，標示 n。
- 明確說「predicted σ 不是誤差保證，也不是 conformal interval」。

**理由：** 這一層的目的是審計現有可靠度訊號，不是再發明一個不確定性模型。任何新特徵都會引入 selection 與 tuning，讓 negative result 變得不可解釋。

### D7. 選擇性預測與 coverage

**決策：**

- 以 predicted reliability 排序 clips，產生 coverage–error curve；目標 coverage 80%，但 retained 只有 58/100；套用 subject-retention 規則後 primary 是 53/100（9 位受試者，排除 OAW13／OAW14，18.2% subject exclusion）。
- 報告三個點：100% coverage、retained set（58 clips）、primary set（53 clips）。不可把 58-clip 的結果說成 80% coverage，也不可把 53-clip 的 MAE 說成 80% coverage 的 MAE。
- G2／S1／S2 的 `not_estimable` 要與 coverage shortfall 一起顯示；不要只寫「未達標」。
- False-confidence 要報 numerator／denominator（1/1）與 threshold（5 steps/min、ESS≥2）；強調 n=1 的限制。

**理由：** 這是報告最重要的 negative result 之一。若把 coverage shortfall 藏起來，整個 abstention 論述會變成誤導。

### D8. 35 條件壓力測試

**決策：**

- 沿用 `stress_pose.json` 的 35 個條件與 ranking policy（7 個方法、Oracle 排除、ascending subject-level MAE、tie 用固定順序）；不新增條件、不改 seed。
- 報告每個 family 的代表性條件，而不是 35 條全列；完整表放 speaker notes／QA。
- 主要數字：P2 MAE range 0.975–4.990；worst `jitter_4` 4.990、`window_shift_p1p0` 3.541、`missing_60` 2.423；top method changed 12/35；Detectron top 24/35、P2 top 7/35；P2 mean rank 2.0、worst rank 3.5。
- 這些是 descriptive；不做 p 值、不說「顯著」。ranking stability 用 top-method change 與 rank Spearman 描述。

**理由：** 35 個條件已經跑完且 canonical；重新設計會浪費時間，也會讓結果變成 exploratory。報告的價值在於解釋「哪些擾動是第一階」，不是增加條件數量。

### D9. 影片長度與時間窗（新 canonical）

**決策：**

- 新增一個 window-length／position 分析：對每個 clip，取 centered fixed-duration windows（至少 3、4、5、6、8、10 秒；若 clip 較短則跳過或標記），重跑 preprocess／events，計算 cadence；比較同一受試者在同一 window length 下的 subject-level MAE 與 failure rate。
- 必須有 paired full-clip reference（同一群 clips 的 full-clip cadence），不可拿不同 clip 集合的 MAE 直接比較。
- 最小可用長度的規則（descriptive，不是新 gate；門檻是報告用 tolerance，不是臨床門檻）：最短 duration 需同時滿足（a）failure rate ≤10%、（b）subject-level MAE ≤2.0 steps/min、（c）與 full-clip 的 paired MAE 差異 ≤0.5 steps/min。若沒有 duration 滿足，報告「沒有安全的短窗口」，並建議使用完整 steady-state。另以 sensitivity 呈現較寬／較嚴的 tolerance，避免把單一門檻當成普適答案。
- 另一個更生理的呈現：event detector 需要 ≥4 pooled stride intervals；以每位受試者的 cadence 換算「至少需要幾個週期」，說明為什麼單一秒數門檻不適用於慢速步態。

**理由：** 「影片多短才不能信」是 checklist 的第一道門檻，也是實務上最容易遇到的問題。現有 exploratory sweep 顯示 3 秒窗口大量失敗、4–8 秒誤差仍高，但沒有 canonical 結果；這個主題不能用 exploratory 數字假裝是最終答案。

### D10. 跨模型一致與 common-mode（新 canonical）

**決策：**

- 對每個 complete-case clip，計算三個模型 cadence 的 max–min range（disagreement）與 max absolute error；報告 Spearman ρ 與散點圖。
- Common-mode failure 的定義沿用現有 fusion gate：三個模型都超過誤差閾值（5 steps/min）且 ESS≥2；報告案例數、案例細節（不含 participant 影像）與「n=1」的限制。
- 另外報告 19 個 heuristic `common_mode_risk` flags，但明確說它們是 rule-based risk flags，不是 validated detector。
- 結論只能是「agreement 是 warning，不是 proof」；不能說「我們偵測到 common-mode」。

**理由：** 現有 agreement 分析是 exploratory，且只有 1 個 common-mode case；這個主題的價值是承認「不知道」，而不是發明一個看似有效的 abstention。

### D11. 跨相機 transport 與外部測試協定（新 canonical）

**決策：**

- **RQ4 主分析是 TOAGA 內的 cross-camera transport，不是 Health&Gait external validation。**
- 對每個 held-out participant p，做兩個方向：
  - **top→bottom**：用其他 10 位受試者的 top clips fit reliability ridge 與 common-mode thresholds；在 p 的 bottom clips 上測試。
  - **bottom→top**：反向。
- p 的 top 與 bottom clips 都不得進入訓練；不是只留 target camera。這是 participant-disjoint＋camera-disjoint。
- **Same-camera LOSO baseline**：其他 10 位受試者在 target camera 訓練、p 在 target camera 測試；用來算 ΔMAE＝cross-camera − same-camera。兩個方向都做，paired by participant。
- 每個 held-out participant 的 target camera clips 數是 2–6（總共 44），不是固定 4；fold 大小依實際 clips 數。
- 完整 scheme 必須真的執行：P2 weights、ESS≥2、common-mode flags、reliability ranking；不得只跑 single-model cadence。
- 分析單位：participant-level MAE（11 位受試者）；clip-level 只用於 coverage、ESS、common-mode 描述。Bootstrap 以 participant 為 cluster。
- 預先登記 T1／T2／T3（見 gates）；T1 的 0.30 沿用 G4 門檻，T2 的 80% 沿用 coverage target，T3 只描述，不新增調參。
- T1／T2 以兩個方向 pooled 為 primary，direction-specific 放 backup；T1 同時報 overall 與 within-subject ρ，primary 是 overall。
- 若 target camera 的 cell n 太小（<2 clips/subject）或 direction 混淆，只報 descriptive，並在 limitation 說明。
- **External harness：** 新增 `ExternalDatasetAdapter` protocol 與 `TransportEvaluator`，要求每個 clip 至少 2 個已產生的 pose models（3 個優先），或來源影片讓 harness 重跑至少 2 個模型；另需 reference cadence、participant ID、fps、view、timestamps、keypoints、confidence。少於 2 個 models 時 fail closed，回報 `not_testable`，不得退化成 single-model transport。
- **External protocol：** 文件化最小資料契約、participant-level split、frozen config、no tuning、報告 accuracy／coverage／false-confidence／calibration／manifest；用 synthetic multi-model fixture 測 harness end-to-end。
- **Health&Gait：** 只作 single-model portability appendix；報告 AlphaPose-only 的 MAE／bias／r，明確寫「不能測 fusion／ESS／common-mode」。不進主 deck 的 L4；最多在 limitation 用一句話與 QA 文件引用。
- **No fallback：** 若 cross-camera transport 來不及或無法跑，刪掉 RQ4 panel；不可用 Health&Gait single-model 結果補洞。

**Dataset readiness matrix（給 deck 與 QA）：**

| 資料集 | 多模型 pose | 來源 RGB | reference cadence | full scheme testable | 能回答什麼 |
|---|---|---|---|---|---|
| TOAGA | 3 models（AlphaPose／Detectron／OpenPose） | 有（Videos.zip） | Xsens | 是（cross-camera transport） | RQ1–RQ3、RQ4 相機 transport |
| Health&Gait | 1 model（AlphaPose） | 否（只有 silhouette） | OptoGait | 否（ESS=1；cross-model deviation 無定義） | single-model portability only |
| Future external | ≥2 models 或來源 RGB | 需有 | 需有 | 是（尚未執行） | external validation（protocol 已備） |

**理由：** 這是唯一能在現有資料上真正執行 full scheme 的 transport 設計；它測試相機視角與 participant 的 shift，但不測試新族群、新參考系統、新 protocol。External harness 讓 scheme 對未來資料集可測試，但報告不宣稱已經 external validated。

### D12. Trust checklist 的結構

**決策：** Checklist 是 evidence-graded synthesis，不是 validated score。至少包含以下 6 個 first-order 條件；每條都要有 evidence grade、action、與來源：

| 條件 | 證據 | Action | Grade |
|---|---|---|---|
| 影片長度／步態週期數 | D9；event config ≥4 stride intervals | 少於建議週期數 → stop；短於 empirical minimum → caution | Strong／Moderate |
| 缺失率與長 gap | stress `missing_20/40/60`；60% 最傷 | >40% → caution；>60% → stop | Moderate（synthetic） |
| 時間窗位置 | stress `window_shift_p0p5/p1p0`；+1s 最傷 | 裁掉 steady-state 結尾 >0.5s → caution；>1s → stop | Strong |
| 模型選擇 | RQ1；Detectron 點估計最好、OpenPose 明顯差 | OpenPose → independent check；未報告 model/version → stop | Strong |
| 跨模型一致 | RQ3c；agreement／common-mode 分析（D10 canonical） | 強烈分歧 → caution；一致 → 仍不保證 | Moderate／Weak |
| 相機視角與場域 | D11；cross-camera transport（T1／T2／T3）；Health&Gait 只作 single-model caution | 不在 TOAGA 相機／族群範圍 → 不宣稱可用；需要外部多模型資料集 | Moderate（pending D11）；若 T1／T2 不支持則 Weak |

- 其他條件（jitter、fps、camera position、calibration）放 speaker notes／QA，不擠進同一張表。
- 每一條都要說「這不是臨床門檻」；checklist 的用途是決定「要不要報告這個數字」，不是「這個人有沒有問題」。
- 顏色只輔助，action 必須有文字（report／caution／stop）。

**理由：** 8 分鐘的聽眾記不住 10 條；6 條 first-order 條件已經足夠。Checklist 必須可操作，但不能假裝是 validated decision rule。

### D13. 主題式敘事、目錄與頁面標題

**決策：**

- 先分十個區段：首頁、目錄、研究目的、研究動機、研究方法、研究成果與貢獻、研究限制、結論、參考文獻、尾頁。每個區段先寫「這一區段要讓聽眾知道什麼」，再決定需要幾頁。
- 頁數彈性：建議 20–27 頁，但不把頁數當驗收條件；不為湊頁數加頁，也不為壓頁數刪必要證據。8 分鐘的時間預算是固定約束。
- **頁面標題：** 除首頁與尾頁外，每一頁的標題列直接使用區段名稱（目錄、研究目的、研究動機、研究方法、研究成果與貢獻、研究限制、結論、參考文獻）。同一區段內不另創 claim title；要讓聽眾帶走的一句話放在頁內 takeaway 或圖說。
- **目錄頁：** 放在首頁之後，列出七個內容區段（研究目的、研究動機、研究方法、研究成果與貢獻、研究限制、結論、參考文獻）與各區段起始頁碼；頁碼由 deck builder 依最終頁數產生，不硬編碼。目錄不是摘要頁。
- 時間以區段分配（見上表），總計 446 秒（7:26），留 34 秒緩衝。若確認 10 分鐘，把時間加在研究方法與成果的解釋與停頓，不新增主題。
- 不把 backup slides 放進主 deck；Q&A 用 separate `docs/qa.md`，必要時在 speaker notes 提供補充數字。
- 研究目的放在研究動機之前：先說要回答什麼，再說為什麼重要。

**理由：** 頁數是排版結果，不是研究結構。先固定主題與每個主題的證據，頁數自然會落在合理範圍；標題用區段名稱可以讓觀眾隨時知道自己在哪裡，也避免每頁硬擠一句 claim title。

### D14. Deck data contract

**決策：**

- 建立一個 typed `ReportData`（dataclass 或 Pydantic）作為簡報的唯一資料來源；以十個主題區段組織（cover、toc、purpose、motivation、methods、results、limitations、conclusion、references、closing），每個區段含區段名稱、內容、來源；目錄頁含各內容區段的起始頁碼。資料欄位至少包含：title、subtitle、thesis、toc entries、visual assets、dataset summary、method summary、gates、accuracy rows、reliability summary、coverage summary、stress summary、window summary、agreement summary、transport summary、external readiness、dataset readiness、checklist rows、limitations、references、provenance。
- `ReportData` 由一個 builder 從 canonical artefacts 產生，輸出 `deck_numbers.json`；deck builder 只讀這個檔，不直接讀 raw results，也不硬編碼數字。
- `deck_numbers.json` 必須記錄每個數字的來源 artefact、run_id、欄位路徑；若某個數字找不到來源，builder 直接 fail。
- 若 canonical artefact 的 `git_dirty=true`、design incomplete、或 gate 狀態缺失，builder fail；不可產生「看起來完整」的 deck。

**理由：** 這是避免「投影片數字與結果不一致」的唯一可靠方法。舊 deck 的硬編碼數字與手動圖表是前一次被批評的原因之一。

### D15. 圖表與視覺

**決策：**

- 16:9；白／off-white 背景；一個主要 accent（深藍或深綠）＋ quality flag 的 amber／red；left／right 或 FGS／UGS 用不同形狀＋顏色，不只顏色。
- 字型使用系統可用的 CJK 字型（Noto Sans CJK TC／Microsoft JhengHei fallback）；body ≥18pt、title ≥28pt、footnote ≥12pt；數字用 tabular figures。
- 每張資料圖都要有：單位、座標軸標籤、n、資料來源、文字 takeaway；圖表不要用 3D、不要用裝飾性 gradient。
- 每張圖都要有 alt text（PPTX 的 alt text 欄位），描述趨勢與關鍵數字。Transport 圖用 paired dumbbell；dataset readiness matrix 用文字＋表格，不用真實影像。
- 不放 participant 影片、frames、個別真實 skeleton、face、或可識別的背景；需要示意圖時用 synthetic／abstract skeleton，並標示「illustrative」（見 D21）。
- 參考文獻頁用 8–10 個關鍵文獻；完整書目在 references 文件。

**理由：** 聽眾包含非專家與可能的遠端參與者；可讀性與可辨識性比裝飾重要。隱私邊界也要求不展示可識別影像。

### D16. 口頭報告與 Q&A

**決策：**

- 8 分鐘 baseline；逐區段講稿以「claim → evidence → caveat → transition」為單位，deck speaker notes 在每頁帶入該區段的開場 claim。時間預算固定 446 秒（7:26）＋34 秒緩衝；以每分鐘 220 單位的混合語言模型估算（CJK 字元計 1、最大英數 token 計 2，例如 P2 只算一個 token），不另設中文字數硬目標。每個區段有獨立秒數上限，工具估算固定落在 446 秒；人工實測必須落在 446–480 秒。
- 講稿 artefact 在沒有實測排練時是 `draft`（`rehearsal.status=pending_human`）；只有記錄到 446–480 秒的人工實測排練才標 `canonical`。工具估算不能代替實測。
- 講稿要為非專家解釋 5 個名詞：pose estimation、cadence、MAE、coverage、common-mode failure；用一句話＋一個數字，不開課。
- 準備 12 題 Q&A，每題 2–4 句；必答題：為什麼只有 11 位？為什麼 cross-camera transport 不是 external validation？為什麼 P2 沒有贏？為什麼不用影片？為什麼 Health&Gait 不能測 full scheme？這能不能臨床用？
- Q&A 的邊界句要預先寫好：「這不是診斷工具」「這個結果不支持臨床決策」「我們只能說在這個場域、這個族群、這個 pipeline 下…」。
- 排練至少 3 次，每次計時；最後一次要錄影／錄音，檢查語速、停頓、轉場與手指／游標動作。

**理由：** 8 分鐘的風險不是內容不足，而是內容太多、語速太快、沒有停頓。逐頁講稿與 Q&A 邊界句可以把風險降到可控。

### D17. 可重現性與 provenance

**決策：**

- 每個 canonical run 都要有 manifest：git commit、`git_dirty`、config hash、input SHA256、uv.lock SHA256、run_id、created_at、output SHA256。
- 簡報的 provenance 頁與 speaker notes 要列出：code commit、canonical artefacts 的 run_id／SHA256、config hash；不要只寫「資料來自 TOAGA」。
- 重跑指令要能在 clean checkout 執行；若需要 external data，README 要寫清楚下載與放置位置，不把資料 commit 進 repo。
- Cross-camera transport 的 manifest 要記錄 source／target camera、每個 fold 的 training／test participants、config hash、input hashes；target labels 不得進訓練。
- 最終 commit 必須 `git_dirty=false`；若結果是在 dirty state 產生，重跑或標記為 exploratory。
- 不接受手動編輯 result JSON、手動截圖、或「上次跑出來是這樣」的口頭數字。

**理由：** 這是 repo 的硬規則，也是委員會對前一份提案的批評之一。Negative result 更需要 provenance，因為讀者會懷疑「是不是跑壞了」。

### D18. QA 與數字審計

**決策：**

- `deck_numbers.json` 是唯一數字來源；deck builder 不允許直接寫入 float／int 常數（page number、年份、DOI 除外）。
- QA 腳本檢查：十個必要區段齊全（含目錄）、目錄頁碼與實際起始頁一致、無 placeholder（TODO／TBD／XX／lorem）、無空文字框、無溢出（文字框邊界）、PDF 與 PPTX 頁數一致、圖表檔案存在、每個 canonical artefact 的 run_id 與 deck provenance 一致。
- 數字審計：抽取 PPTX 文字，檢查關鍵數字（MAE、ρ、coverage、n、gates）與 `deck_numbers.json` 一致；未知數字要進 whitelist 或修正。
- 版面 QA：渲染成 PNG，檢查 375／768／1024／1440 寬度（或投影比例）沒有重疊、裁切、意外水平滾動、不可讀對比；必要時用 LibreOffice 轉 PDF 後逐頁看。
- 內容 QA：每頁標示區段名稱（首頁與尾頁除外）、有一個 takeaway、一個來源；成果與 transport 區段的數字都能在 speaker notes 找到來源。
- Transport QA：T1／T2／T3 的 status、n、CI 與 `deck_numbers.json` 一致；Health&Gait 不得出現在 L4 主結果；dataset readiness matrix 的每個 cell 有來源。
- 素材 QA：每個內容區段至少一張視覺（首頁、目錄、尾頁不強制）、`visual_assets.json` 完整、檔案存在且解析度足夠、每張圖有圖說／來源／alt text、無可識別影像、synthetic 圖有標示。

**理由：** deck 很容易在最後一刻改一個數字而漏改另一頁；自動化審計比人工校對可靠。

### D19. 資料治理與隱私

**決策：**

- 不 commit 原始影片、frames、pose dumps、embeddings、individual skeletons、participant identity mapping。
- 結果 JSON 只保留 pseudonymous participant IDs（如 OAW01）與 aggregate metrics；不新增姓名、生日、病歷號、session date。
- Health&Gait 的 derived pose 與 metadata 只留在 git-ignored 的資料目錄；它只作 appendix，簡報只放 aggregate table。Cross-camera transport 只放 aggregate dumbbell／table，不放 individual skeleton。
- 對外分享的 PDF 要檢查是否含 individual pose 或可識別背景；必要時只放 aggregate。
- 簡報圖片依 D21：只用 aggregate、資料結構（synthetic／redacted）或 synthetic skeleton；真實影像需授權與隱私審查。
- 執行 `node scripts/check-tracked-secrets.cjs`；確認 staging 沒有 participant data。

**理由：** 這是 repo 的隱私紅線；也是為什麼研究動機用 aggregate 圖與 synthetic skeleton，而不是真實影片。

### D20. 範圍控制與 fallback

**決策：**

- **Must（必須）**：canonical internal／reliability／stress／cross-camera transport 結果、external harness 的 fail-closed 測試、主題式 deck（十個區段，含目錄）、每個內容區段至少一張視覺、8 分鐘講稿、QA、provenance。
- **Should（應該）**：window-length canonical、camera-stratified canonical、agreement canonical；Health&Gait single-model appendix optional。
- **Optional（可選）**：額外圖表、Q&A 擴充、10 分鐘版本。
- 若 Should 某項來不及：簡報刪掉該 panel，或在該主題明確標示 `exploratory` 並在 limitation 說明；不可把 exploratory 數字當 canonical。
- 若 cross-camera transport 來不及：刪掉 RQ4 panel；不可用 Health&Gait single-model 結果補洞，也不可把 archived pilot 升格成 L4。
- 若時間不足，優先保住研究成果區段的 RQ1 精度、RQ2 coverage、RQ3 stress、RQ4 cross-camera transport 與 trust checklist；研究動機與研究方法可以壓縮，但不能刪到聽不懂。

**理由：** 一週的時間風險很高；預先定義 Must／Should／Optional 與 downgrade 規則，可以避免最後一刻用不誠實的方式補洞。

### D21. 視覺素材與「原始資料圖片」的定義

**決策：**

- 每個內容區段至少一張視覺（首頁、目錄、尾頁不強制）；沒有視覺的區段，不能只靠文字撐完。
- 「原始資料圖片」定義為**資料結構**的視覺化：資料夾樹、CSV 表頭、JSON schema、manifest 範例，數值用 synthetic 或 redacted；不是參與者影片或真實 pose row。
- 需要「資料長什麼樣子」時，用 `tests/gait_fixtures.py` 的 synthetic pose 產生 skeleton／overlay，標示「illustrative」。
- 真實 TOAGA／Health&Gait 影像預設不使用；若使用者能提供該資料集的授權與同意範圍，才可作為 type D 素材，並在圖說與 references 標註來源、授權與隱私審查。
- 所有素材登記在 `visual_assets.json`；deck builder 與 QA 都讀這份檔。
- 圖表由 canonical artefacts 產生；結構圖由模板產生；synthetic 圖由 fixture 產生；不接受手動截圖或網路圖片。

**理由：** 聽眾需要看到「資料長什麼樣子」才不會覺得結果是空泛的數字；但這個 repo 的隱私紅線不能為了視覺效果而放寬。把「原始資料」定義成結構與 synthetic 範例，可以在不暴露參與者的前提下滿足視覺需求。

---

## Testing Decisions

### 測試 seam

優先使用現有 public seams，不新增平行 pipeline：

1. **Evaluation seam**：`build_units`／`compute_metrics`／bootstrap；用來測 subject-level aggregation、MAE、CI、gate 邏輯。
2. **Reliability seam**：`build_features`／`loso_predict`／`spearman`；用來測 LOSO、overall／within-subject ρ、calibration bins。
3. **Stress seam**：`evaluate_stress`／`default_conditions`／`compare_clean_to_internal`；用來測 35 條件、ranking、clean parity。
4. **New window seam**：一個 pure function，輸入 pose sequence＋window duration，輸出 cadence／status；用 synthetic fixture 測邊界與 failure。
5. **Transport seam**：`build_transport_folds`／`evaluate_transport`／`TransportEvaluator`；用 synthetic multi-model fixture 測 participant-disjoint、camera-disjoint、T1／T2／T3、single-model fail-closed。
6. **Health&Gait appendix seam（optional）**：`parse_health_gait_path`／`load_health_gait_json`／`evaluate_clip`／`aggregate_participant_speed`；用 synthetic JSON fixture 測 schema、trim、aggregation；不得回傳 full-scheme transport 欄位。
7. **Deck data seam**：`ReportData` builder＋`deck_numbers.json`；用 fake canonical artefacts 測 missing／dirty／inconsistent 的 fail 行為。
8. **Visual asset seam**：`visual_assets.json` builder 與 QA；用 fake asset 測 missing／license／alt text 的 fail 行為。

### 單元測試

- **Window length**：固定 synthetic cadence（例如 100 steps/min）產生不同長度的 pose；3 秒應失敗或高誤差、足夠長度應接近 100；clip 邊界、NaN、少於 2 frames、沒有 periodicity 都要有明確 status。
- **Window position**：同一個 clip 的 centered／shifted windows；確認 shift 會改變事件集合，且 paired full-clip reference 正確 join。
- **Camera stratified**：用一個小 fixture，兩個 camera positions、兩個 directions、已知誤差；確認分層 MAE、n、subject clustering 正確；empty cell 回 `None` 而不是 0。
- **Agreement**：三個模型估計＋已知 reference；確認 max range、max error、common-mode 定義、n=1 的處理。
- **Transport**：synthetic 三個 models、已知 cadence、兩個 camera、多個 participants；確認 camera-disjoint fold、participant-disjoint、source-only fit、T1／T2／T3 的計算；single-model fixture 必須回 `not_testable`，不得產生 fusion 數字。
- **Health&Gait appendix**：synthetic JSON（含 null joints、缺 ankle、frame gaps）；確認 path parsing、trim edges、missing fraction、participant×speed median、reference join；確認它不會被標成 full-scheme transport。
- **Deck data**：fake results 缺一個 gate、`git_dirty=true`、coverage 不足；確認 builder fail 或標記，而不是產生預設數字。
- **QA**：fake PPTX 缺區段／頁數不一致、placeholder、溢出文字；確認 QA 腳本抓到。
- **Visual assets**：fake `visual_assets.json` 缺一個區段、alt text 為空、授權不明、檔案不存在；確認 builder／QA fail。
- **Synthetic skeleton**：同一個 fixture 產生 deterministic 的座標；確認不讀取真實 pose 資料。

### Golden／fixture

- 使用現有 `tests/gait_fixtures.py` 的 synthetic pose 產生器；新增 window／transport fixture 時，expected values 由手算或獨立公式給定，不從 implementation 反推。
- Transport fixture 的 expected cadence 用已知 stride（例如 1.0 s → 120 steps/min）手算；expected T1／T2 由獨立公式或手算給定，不從 implementation 反推。
- Deck QA 用一個小型 `ReportData` fixture，不依賴完整 deck 真實內容；確保 CI 可以在沒有資料的情況下跑。

### 指令

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
node scripts/build-agents-md.cjs
node scripts/check-tracked-secrets.cjs
git status --short
```

簡報與 PDF 的 QA 指令由 deck ticket 定義；至少包含 page count、placeholder scan、PDF render、number audit。

### 不做

- 不 mock internal stages 來測 integration；在 public seam 測。
- 不測 private helper 的實作細節；測行為與輸出。
- 不把 exploratory notebook 的數字寫進 test expected。
- 不為了讓測試通過而調 gate 或放寬 tolerance。

---

## Out of Scope

- 新的 pose estimation 模型、模型訓練、fine-tuning、或新的 fusion 方法。
- 重新設計 P2、調整 ridge alpha、增加 reliability 特徵、或改 common-mode threshold。
- 在 Health&Gait 上調參、選門檻、或挑選有利的 speed／age 子群；Health&Gait 只作 appendix，且只用 frozen config。
- 真正的 external multi-model validation：目前沒有可用的外部多模型資料集；本報告只提供 harness 與 protocol，不宣稱已完成。
- 把 Health&Gait 的 single-model 結果當成 full-scheme transport 或 external validation；single-model 的 ESS=1，fusion／common-mode 沒有執行。
- 來源影片處理、tracking 品質分析、occlusion 標註、camera calibration。
- 使用真實參與者影片、frames、或個別真實 skeleton 作為簡報素材（除非另有書面授權與隱私審查）。
- 像素到公尺的 calibration；cadence 是 temporal metric，不需要 metric calibration，但 spatial metrics（speed、stride length、step width）不在本報告範圍。
- 臨床效度、診斷、跌倒預測、治療效果、cost-effectiveness、或任何 clinical outcome。
- 前瞻研究、test–retest、inter-rater reliability、multi-site validation。
- 輔助器具（cane／walker）分層：本報告不使用 per-clip 輔助器具標註，樣本也不足以支撐分層推論。
- 新增 participant 資料、聯絡 dataset authors、或取得未釋出的影片。
- 重複使用 archived `proposal-rewrite` 的 12 張 ticket、舊 deck builder、舊 deck 數字、或 `wip/` 的 exploratory 結果作為最終數字。
- 把主 deck 擴充成 appendix；Q&A 另存文件，不進主 deck。
- Web UI、互動式 dashboard、或即時推論系統。

---

## Further Notes

### 已知證據錨點（給實作與 QA 對照）

以下數字是目前 canonical 或已標示 exploratory 的錨點；**spec 不重新調參**。簡報只能使用 canonical 數字；exploratory 數字只能作為設計參考，不能直接放進 final deck。

| 錨點 | 數值 | 來源／狀態 |
|---|---|---|
| TOAGA pose files | 394；383 cadence-ok；11 `no_periodicity` | `pipeline_parity.json`；canonical |
| TOAGA participants | 14 released；11 with Xsens；3 without reference | `reliability.json`／Table1；canonical |
| Analysis set | 100 unique clips；287 model-clip rows；88 complete triples；11 subjects | `internal.json`；canonical |
| Model MAE（subject-level, 88 clips） | Detectron 1.235；P2 1.311；Median3 1.324；AlphaPose 1.777；Mean3 4.339；Confidence-weighted 5.210；OpenPose 9.926；Oracle 1.148 | `internal.json`；canonical |
| Worst-subject MAE | Detectron 2.956；P2 2.956；AlphaPose 4.615；Median3 4.001；OpenPose 28.571 | `internal.json`；canonical |
| P2 vs Detectron | MAE diff +0.076；0 wins／10 ties／1 loss；Wilcoxon p=1.0 | `internal.json`／`head_to_head`；canonical |
| Reliability | overall ρ=0.366（subject-clustered 95% CI 0.256–0.488）；within-subject ρ=0.606；G4 point-estimate pass，CI 跨門檻 | `internal.json`／`reliability.json`；canonical |
| Calibration bins | lowest σ 1.08→abs error 1.91；highest σ 7.12→15.05；middle 非單調 | `internal.json`；canonical |
| Coverage | 80% target；retained 58/100；primary 53/100（9 subjects；排除 OAW13／OAW14，18.2% subject exclusion）；G2/S1/S2 not estimable | `internal.json`；canonical |
| False confidence | 1/1；rate 1.0；threshold 5 steps/min；ESS≥2 | `internal.json`；canonical |
| Stress | 35 conditions；P2 0.975–4.990；`jitter_4` 4.990、`window_shift_p1p0` 3.541、`missing_60` 2.423；top method changed 12/35；Detectron top 24/35；P2 top 7/35；P2 mean rank 2.0／worst 3.5 | `stress_pose.json`；canonical |
| Window sweep | 3s failed 60/96；4–8s subject-level MAE ~4.1–7.0 vs ~1.5 full clips | exploratory；**不可放 final deck**，需 D9 canonical |
| Camera breakdown | AlphaPose top/bottom、Detectron top/bottom、OpenPose top/bottom 的 exploratory 數字 | exploratory；**不可放 final deck**，需 D5 canonical |
| Agreement | max disagreement vs max error ρ=0.92；1 common-mode failure | exploratory；**不可放 final deck**，需 D10 canonical |
| Health&Gait | 29 participants、200 clips、57 participant×speed、41 usable；MAE 20.9、bias +11.4、r=0.23；FGS 11.8／UGS 25.1；38/41 units <40 歲；clips 2.9–6.9 s | archived pilot；**只作 single-model portability appendix**；不可放 L4 主證據 |
| Cross-camera transport | 88 complete triples、44 top／44 bottom；T1／T2／T3 待跑 | **D11 canonical；尚未產生數字** |

### 風險與 fallback

| 風險 | 影響 | 對策 |
|---|---|---|
| 一週時間不足 | Should 分析或 deck QA 壓縮 | Must 優先；Should 逐項 downgrade；不用 exploratory 冒充 canonical |
| Window-length canonical 太久 | 研究成果的 window 主題沒有 final 曲線 | 先以 event config 的 ≥4 stride intervals 說明生理下限；empirical curve 若來不及，標 exploratory 並在 limitation 說明 |
| Cross-camera transport 跑不出來 | RQ4 沒有主結果 | 先寫 transport seam＋synthetic fixture；若 Day 2 還沒跑通，刪掉 RQ4 panel；不可用 Health&Gait 補洞 |
| 沒有外部多模型資料集 | external validation 無法完成 | 明寫「not estimable」；提供 external harness＋protocol＋dataset readiness matrix；不宣稱 validation |
| 11 位受試者 CI 太寬 | 前三名看起來都一樣 | 這正是結果；用 dot plot＋CI 呈現，不要用排名製造假精確 |
| 主題太多、頁數太擠 | 文字溢出、語速太快 | 每頁一個 claim；砍 secondary 細節；完整表放 notes／QA |
| 數字不一致 | 審查者不信任 | `deck_numbers.json` 單一來源＋QA audit；final commit clean |
| Cross-camera 被誤讀為 external validation | 研究誠信受損 | 相關主題標 cross-camera transport；limitation 明寫同資料集、同 reference、同 protocol |
| Health&Gait 被誤讀為 full-scheme transport | 研究誠信受損 | 只放 appendix；明寫 ESS=1、fusion／common-mode 未執行 |
| 隱私 | 不能分享 | 只放 aggregate／synthetic／structure；真實影像需授權；跑 secrets scan |
| 圖片與數據不一致 | 觀眾不信任 | 圖表由 canonical artefacts 產生；`visual_assets.json` 登記 |

### 開放決策（預設值）

1. **口頭長度**：預設 8 分鐘（7:26＋34 秒緩衝）；若確認為 10 分鐘，只加細節與停頓，不加主題。
2. **報告日期／檔名**：預設 `期末報告_2026-12-09`（依實際交付日調整）；PPTX／PDF 不進版控，builder 進版控。
3. **P2 的稱呼**：預設「可靠度加權融合（P2）」；第一次出現時說「這是檢驗可靠度訊號的探針，不是部署方法」。
4. **研究動機的代表 clip**：預設用「88 個完整三元組中 cross-model range 最大且三模型都 ok」的 clip；選取規則寫在 `deck_numbers.json`。
5. **Checklist 列數**：預設 6 列；jitter／fps／camera／calibration 放 notes 與 QA。
6. **Health&Gait 是否放主 deck**：預設**不放**；只作 appendix 的 single-model portability caution。主 deck 的 L4 用 cross-camera transport。
7. **真實影像**：預設不使用；若你要放 TOAGA 的公開發表圖，先確認授權與同意範圍，並在圖說標註。
8. **原始資料圖片的形式**：預設資料夾樹＋CSV 表頭＋synthetic 幾行；若你要真實 CSV 截圖，數值仍需 redact。
9. **External dataset**：預設不新增下載；若找到公開、多模型、有 reference 的資料集，先用 harness 檢查資料契約，再決定是否納入；不可為了湊 external validation 而降低標準。

### 名詞

- **步頻（cadence）**：steps/min；不是 strides/min。文中所有 cadence 數字都是 steps/min。
- **受試者層級 MAE**：每位受試者先取 clip cadence 的 median，再對 11 位受試者算 absolute error 的 MAE。
- **完整三元組（complete triple）**：同一個 unique clip 在三個模型都有 `ok` cadence。
- **Coverage**：選擇性預測保留的 clips／全部 clips；本報告的 primary coverage 是 53/100，不是 80%。
- **Common-mode failure**：三個模型在同一個 clip 都超過誤差閾值；本報告只有 1 例。
- **Single-model portability check**：把 frozen single-model cadence pipeline 套到另一個資料集，描述誤差；不是 full-scheme transport，也不是 external validation。
- **Cross-camera transport**：在同一個資料集內，把完整 scheme 在一個相機視角上 fit，搬到另一個相機視角與 held-out participants；不是 external validation。
- **External test protocol**：一份資料契約＋harness＋預先登記的評估流程，讓未來的外部多模型資料集可以測試 full scheme；本報告不宣稱已執行。
- **Dataset readiness matrix**：列出每個資料集能測哪些 component（single-model cadence／fusion／ESS／common-mode／external validation），以及缺什麼欄位。
- **Trustworthiness**：在 stated use、stated population、stated acquisition conditions 下的 fit-for-use；不是診斷或臨床效度。
- **原始資料結構圖**：資料夾樹、CSV 表頭、JSON schema；不是參與者影像。
- **Synthetic 示意圖**：由 fixture 產生、標示 illustrative 的 skeleton／pose overlay。

### 參考文獻方向

- TOAGA：Mehdizadeh et al. 2022, *Scientific Data* 9:398.
- Health&Gait：Zafra-Palma et al. 2025, *Scientific Data* 12:44.
- Pose models：Cao et al. 2021 (OpenPose)；Fang et al. 2023 (AlphaPose)；Wu et al. 2019 (Detectron2).
- Video gait validity：Stenum et al. 2021；Michelini et al. 2020；Needham et al. 2021；Wade et al. 2022.
- Gait events：Zeni et al. 2008；Ghoussayni et al. 2004.
- Calibration／selective prediction：Guo et al. 2017；Geifman & El-Yaniv 2017；Angelopoulos & Bates 2021.
- External validation／robustness：Steyerberg & Vergouwe 2014；Hendrycks & Dietterich 2019.
- Clinical context：Studenski et al. 2011.

完整書目與 DOI 以 `docs/proposal-2026-11-18/references.md` 為基礎更新；新增文獻必須查證，不可幻覺。

### 最後原則

- **Negative result 是結果，不是失敗。** 報告的價值在於界定可信範圍，而不是證明 P2 有用。
- **不要用「模型排名」代替「條件」。** 同一個模型在不同影片、不同缺失率、不同場域下，可信度不同。
- **不要用「平均」代替「個體」。** 11 位受試者的 worst case 與 CI 要跟 MAE 一起看。
- **不要用「agreement」代替「正確」。** 三個模型可能一起錯；n=1 的 common-mode 證據只能說「不知道」。
- **不要用「external pilot」代替「external validation」。** 沒有來源影片、只有 AlphaPose、族群不同，就是 single-model portability check。
- **不要用「cross-camera transport」代替「external validation」。** 同一個資料集、同一個 reference、同一個 protocol，只能說相機視角 transport。
- **不要用「Health&Gait」代替「full scheme」。** 單模型沒有 fusion、沒有 ESS、沒有 common-mode；它不能回答 RQ4。
- **不要讓簡報比資料更自信。** 每個數字都要有來源、每個 claim 都要有邊界。
- **不要用「視覺」代替「證據」。** 每張圖都要有來源、n、單位；synthetic 要標示。
- **不要用「真實影像」換取說服力。** 隱私紅線不能交易。

---

## Definition of Done

- [ ] 本 spec 經使用者確認，tickets 已拆分並核准。
- [ ] Must canonical 結果可在 clean checkout 重跑；manifest 完整、`git_dirty=false`。
- [ ] Should 四項（window-length、camera-stratified、agreement、cross-camera transport）逐項完成或明確 downgrade；完成項 canonical 化，未完成項在簡報與 limitation 如實標示；Health&Gait appendix 為 optional。
- [ ] 主題式 deck（十個必要區段，含目錄）由 `ReportData`／`deck_numbers.json` 生成；無硬編碼數字、無 placeholder、無溢出。
- [ ] 每個內容區段至少一張視覺（首頁、目錄、尾頁不強制）；`visual_assets.json` 完整；每張圖有圖說、來源、alt text；無真實參與者影像。
- [ ] 研究限制區段有 dataset readiness matrix，清楚標示 TOAGA／Health&Gait／future external 各自能測與不能測的 component。
- [ ] PDF 與 PPTX 頁數一致；兩者的數字與 canonical artefacts 一致。
- [ ] Cross-camera transport 的 T1／T2／T3 已跑完或明確標 `not_estimable`；external harness 在 single-model fixture 上 fail closed。
- [ ] 8 分鐘講稿完成，實測 7:26–8:00；Q&A 12 題完成。
- [ ] 每頁標示區段名稱（首頁與尾頁除外）、有 takeaway、有來源；成果區段的數字有 speaker notes 來源。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 全綠。
- [ ] `node scripts/check-tracked-secrets.cjs` 通過；staging 沒有 participant data、影片、frames、pose dumps。
- [ ] 最終 code review（standards＋spec 兩軸）完成；findings 已修復。
- [ ] 文件同步：README、references、CONTEXT（若需要）、spec 與 tickets 狀態。
- [ ] PR title／description 與 branch 的原始需求、變更內容、negative results 一致；與 main 無衝突。
