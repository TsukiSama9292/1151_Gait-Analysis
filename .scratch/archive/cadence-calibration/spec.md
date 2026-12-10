# Spec — 步頻量測的可信邊界：受試者層級校準與最終報告

**Feature slug:** `cadence-calibration`
**Status:** `completed`
**Date:** 2026-12-05
**Branch:** `feat/cadence-calibration`
**Owner:** 研究者（AI/CV）＋ 臨床評估與研究作業
**Public deliverable:** 兩份簡報——先導提案（既有）與期末報告（25 頁、10 分鐘）；期末報告直接覆蓋 `results/deck/期末報告_2026-12-09.pptx`／`.pdf`
**Internal deliverable:** 本 spec、tickets、canonical 校準 artefact、exploratory 權重 artefact、report data、visual registry、10 分鐘講稿、QA

> **一句話：** 這份研究把步頻從「一個點估計」推進到「一個有覆蓋率的區間」，並且把「什麼時候應該停止報告」寫成可檢查的邊界；如果 11 位受試者只能支撐較寬的區間，如實報告，不移動門檻。

---

## 問題陳述

### 從「點估計」到「可信區間」

先前研究已經回答了一部分問題：在 TOAGA 的高齡者樣本裡，哪個姿勢模型的步頻平均誤差較小、可靠度訊號能不能排序誤差、哪些擾動會讓結果變差，以及跨相機視角能不能搬運。這些結果很重要，但它們仍然停在「一個數字」：給定一位新的高齡者，系統輸出一個步頻值，卻沒有回答「這個值有多可靠」、「真實值可能落在哪裡」、「什麼時候應該停下來、不要報告」。

對量測研究來說，這是一個缺口。平均誤差小，不代表單一位受試者的誤差一定小；可靠度能排序，也不代表區間有覆蓋率保證。先前研究已經看到這個問題：選擇性預測的 80% 覆蓋率只達到 53/100，可靠度排序的信賴區間跨過預先設定的門檻，跨相機的完整方案也沒有獲得支持。這些結果不是「方法失敗」，而是指出下一個問題：**我們能不能把步頻從點估計，升級成一個說得清楚覆蓋率與寬度的區間？**

### 先前研究留下的缺口

- **模型排名不穩定。** Detectron 的平均絕對誤差是 1.235 步/分鐘，P2 是 1.311，Median3 是 1.324；前三名的信賴區間重疊，配對檢定沒有顯示差異。把「Detectron 最好」當成主要結論，會超過資料能支持的範圍。
- **可靠度只能排序，不能保證。** 可靠度分數與真實誤差的 Spearman 相關是 0.366，但受試者叢集信賴區間是 0.256–0.488，跨過預先設定的 0.30；而且排序能力不等於區間校準。
- **覆蓋率不足。** 以 clip 層級做選擇性預測時，80% 目標只保留 53/100 個 clips（9 位受試者），後續的選擇性誤差門檻無法估計。
- **跨相機與共同失效的證據很薄。** 跨相機 transport 整體不被支持；共同失效只有 1 個案例。這些是邊界，不是這次要假裝解決的問題。
- **缺少「一位新受試者」的區間。** 先前的 coverage 曲線是 clip 層級的選擇性預測，不是受試者層級的共形區間；它不能回答「給這位新受試者一個 80% 區間，覆蓋率是多少、區間多寬」。

### 這次要回答的四個問題

1. **主要問題：** 對 Detectron 的受試者層級步頻估計，做 11 人輪流留一的共形校準，80% 區間能不能達到至少 9/11 的命中人數，且平均寬度不超過 5.0 步/分鐘？
2. **次要問題：** 90% 區間的命中人數與寬度是什麼？提高把握度要付出多少寬度代價？
3. **探索問題：** 三個模型的固定權重（非負、加總 100%、無截距）能不能改善點估計？格子搜尋與基因演算法的結果是否不同？加權估計本身是否也能被校準？
4. **邊界問題：** 在 11 位受試者、單一資料集、沒有外部多模型資料的條件下，哪些結論可以說、哪些只能說「不知道」？什麼時候應該停止報告一個步頻值？

### 使用者的真實問題

使用者要在 10 分鐘內，用一份完整的期末報告，讓不是姿勢估計專家的聽眾理解：

- 為什麼「平均誤差」不足以支撐一個可信的步頻值。
- 我們做了什麼校準、結果如何、哪些成功了、哪些沒有。
- 權重探索是一條誠實的嘗試，不是主要結論；如果沒有改善，就說沒有改善。
- 這份研究不是診斷、不是跌倒預測、不是治療建議，也不是外部驗證。
- 下一個人拿到這個系統時，應該先看什麼、什麼時候應該停。

---

## 解決方案

### 研究主張

**步頻量測的價值，不在於選出哪一個模型，而在於能否說清楚這個數字在什麼條件下可信、什麼時候應該停止報告。**

這次的作法不是再發明一個融合方法，而是把「不確定性」放到主要位置：

- 以 **Detectron** 作為主要估計器，因為它是目前最準、最簡單、且沒有在 TOAGA 上重新訓練的固定模型；這讓共形校準的假設最少。
- 以 **受試者層級** 為分析單位：每位受試者先把接受的 clips 聚合成一個步頻，再做校準；clip 層級只作描述，不用來膨脹信心。
- 以 **11 人輪流留一** 的共形預測建立區間：每次用其他 10 人決定區間寬度，被留下的人用來檢查；有 fitting 的加權程序用真正的 jackknife+（不是 CV+）。
- 以 **80% 區間** 為主要輸出，**90% 區間** 為次要輸出；**停止報告** 是區間的應用，不是另一個未驗證的分類器。
- 以 **固定權重探索** 作為次要探索：格子搜尋為主、基因演算法為輔，先用事先寫好的規則比較，再決定要不要說它有優勢。

### 主要輸出與次要輸出

| 層級 | 輸出 | 角色 |
|---|---|---|
| 主要 | Detectron 的受試者層級 80% 共形區間：命中人數、平均寬度、逐人結果、部署區間 | 主要結論 |
| 次要 | 90% 區間：命中人數、平均寬度、與 80% 的寬度取捨 | 次要結論，不取代 80% |
| 次要 | 停止報告的 descriptive 規則：區間無法估計時，不輸出點估計；區間超過實用門檻時，仍輸出區間與點估計，但標示「超出實用門檻」，不單獨呈現點估計 | 區間的應用，不是新分類器 |
| 探索 | 固定權重的格子搜尋與基因演算法：點估計、校準、兩者比較 | 次要探索，不改變主要結論 |
| 邊界 | 風險條件式校準、97 段靈敏度、跨相機與共同失效 | 備份與問答，不進主敘事 |

### 三個貢獻

1. **一個可重現的受試者層級步頻校準。** 在 11 位高齡者、88 個完整三元組上，用共形預測建立 80% 與 90% 區間，並同時報告覆蓋率、區間寬度、逐人命中與部署區間。
2. **一個誠實的校準結果。** 不管結果是「校準有效且夠窄」、「校準有效但太寬」或「覆蓋率不足」，都用事先設定的判定報告；不因為結果不漂亮就換門檻或換主要輸出。
3. **一個事先登記的權重探索。** 用固定的三模型權重、格子搜尋與基因演算法、嵌套留一受試者評估，測試「調整權重會不會更好」；如果沒有，就說沒有，並保留最簡單的作法。

### 不是什麼

- 不是新的姿勢估計模型、新的融合架構、或新的可靠度模型。
- 不是外部驗證；Health&Gait 只有 AlphaPose，不能測試 Detectron 為主的校準方案。
- 不是臨床決策工具；沒有診斷、跌倒預測、治療效果或臨床結局。
- 不是「80% 區間已經可以臨床使用」；它是一個統計區間，不是臨床保證。
- 不是模型排名研究；Detectron 是主要估計器，不是「冠軍」。
- 不是第三份簡報；公開簡報只有先導提案與期末報告兩份。

### 聽眾聽完應該能回答

1. 為什麼只有平均誤差，不足以支撐一個可信的步頻值？
2. 80% 區間是什麼意思？這次的命中人數、平均寬度、逐人結果是多少？
3. 主要結果有沒有達到事先設定的標準？90% 的取捨是什麼？
4. 固定權重有沒有改善？格子搜尋與基因演算法差多少？
5. 什麼時候應該停止報告一個步頻值？
6. 這份研究的邊界在哪裡？為什麼不能說它是臨床驗證或外部驗證？

---

## 研究問題

### 研究問題一：80% 區間

對 Detectron 的受試者層級步頻估計，使用 11 人輪流留一的共形校準，80% 區間在 11 位受試者上的命中人數與平均寬度是多少？是否達到至少 9/11 命中、平均寬度不超過 5.0 步/分鐘？

**子問題：**

- 88 個完整三元組的主要結果是什麼？
- 97 個 Detectron 可用 clips 的靈敏度結果是什麼？為什麼它與 88 段不同？
- 逐人命中與未命中的模式是什麼？未命中的受試者誤差有多大？
- 部署區間（用全部 11 人校正，給未來一位新受試者）與評估區間（留一評估）差多少？

### 研究問題二：90% 的取捨

90% 區間的命中人數與平均寬度是多少？與 80% 相比，多出來的寬度是否換到足夠的命中人數？90% 的結果是次要輸出，不能因為它通過就說 80% 也通過。

### 研究問題三：固定權重探索

三個模型的固定權重（非負、加總 100%、無截距）能不能改善受試者層級點估計？格子搜尋與基因演算法在嵌套留一受試者評估下，樣本外誤差差多少？加權估計本身能不能被校準？

**子問題：**

- 格子搜尋選出的權重是什麼？是否收斂到某個模型？
- 基因演算法是否比格子搜尋好至少 0.10 步/分鐘，且信賴區間不含 0？
- 加權估計的 80%／90% 區間是否比 Detectron 更窄或更寬？
- 如果沒有改善，最簡單的作法是什麼？

### 研究問題四：邊界與停止報告

在 11 位受試者、單一資料集、沒有外部多模型資料的條件下，哪些結論可以說、哪些只能說「不知道」？風險條件式校準能不能縮窄區間？什麼時候應該停止報告？

**子問題：**

- 以可靠度分數中位數分組後，低風險與高風險組的覆蓋率與寬度是什麼？樣本夠不夠？
- 跨相機與共同失效的現有證據，對校準區間的使用意味著什麼？
- 如果區間太寬，報告應該怎麼寫，才不會假裝成功？

---

## 預先設定的成功標準

這些標準在分析前鎖定；**不因為看到結果而調整**。negative、wide、not estimable 都照實報告。

### 80% 與 90%

| 判定 | 80% 區間（主要） | 90% 區間（次要） |
|---|---|---|
| 命中人數 | 至少 9/11 | 至少 10/11 |
| 平均寬度 | 不超過 5.0 步/分鐘 | 不超過 8.0 步/分鐘 |
| 分析單位 | 受試者層級 | 受試者層級 |
| 主要資料 | 88 個完整三元組 | 88 個完整三元組 |
| 靈敏度資料 | 97 個 Detectron 可用 clips | 97 個 Detectron 可用 clips |

- 8/11 是 72.7%，只能寫「接近但未達 80%」，不能寫成功。
- 9/11 是 81.8%，達到預先設定的命中人數；但要同時報告 exact 95% 信賴區間，不能只報點估計。
- 10/11 是 90.9%，達到 90% 的命中人數；11/11 是 100%。
- 平均寬度是「留一評估區間」的平均，不是部署區間的平均；部署區間另外報告。
- 5.0 與 8.0 是實用門檻，不是臨床門檻；報告要明說。

### 判定與寫法

| 情況 | 判定 | 報告寫法 |
|---|---|---|
| 命中人數達標、平均寬度達標 | `supported` | 在預先設定的實用門檻內，校準結果支持這個區間。 |
| 命中人數達標、平均寬度未達 | `supported_too_wide` | 校準有效，但區間太寬，實務上還不能用；限制是資料量與尾端誤差，不是把門檻放寬。 |
| 命中人數未達 | `coverage_below_target` | 未達預先設定的命中人數；照實報告，不改成 90% 當主要結果。 |
| 資料不足或分位數無法估計 | `not_estimable` | 無法估計；說明是樣本數、分位數或缺失資料的限制。 |

**不可做：**

- 不把 `supported_too_wide` 說成失敗，也不說成成功；它是「方法有效，但資料不足」。
- 不把 `coverage_below_target` 說成「模型無效」；它只表示這次沒有達到預先設定的命中人數。
- 不因為 80% 太寬，就把 90% 升為主要結果。
- 不因為 97 段比較窄，就把 97 段說成主要結果。
- 不在看到結果後把 5.0 改成 8.0，或把 9/11 改成 8/11。

### 權重探索的比較規則

| 比較 | 統計量 | 判定 |
|---|---|---|
| 格子搜尋 vs 基因演算法 | 每位受試者的絕對誤差差（格子搜尋誤差 − 基因演算法誤差）；平均差與 95% bootstrap 信賴區間 | 只有平均差至少 0.10 步/分鐘，且信賴區間下限大於 0，才可以說「有探索性優勢」；否則說「沒有達到 GA 優勢門檻」，選比較簡單的格子搜尋，並如實報觀察方向。 |
| 加權估計 vs Detectron | Detectron 誤差 − 加權估計誤差；平均差與 95% 信賴區間 | 信賴區間含 0 → 沒有證據說加權更好；下限大於 0 → 只能說「在這個樣本有探索性訊號」，不能說已驗證。Detectron 是固定模型、用全部 88 段的誤差；加權估計是嵌套留一的樣本外預測，這個比較對加權估計偏保守。 |
| 加權估計 vs P2 | 描述性差異 | 不改變主要結論。 |
| 加權估計的校準 | 80%／90% 覆蓋率與寬度 | 探索性；jackknife+ 的保證至少 1−2α，不能宣稱 80% 或 90% 保證。 |

- 兩個方法用同一批 folds、同一批訓練／測試受試者、同一個聚合方式；不能讓基因演算法用比較多的資料或不同的評估方式。
- 基因演算法若贏過格子搜尋，要加做「預算對齊」檢查：用和格子搜尋相近的評估次數再跑一次；如果優勢消失，就說優勢可能來自搜尋預算，不是演算法本身。若主要比較過關但預算對齊未過關，選出的估計器仍是 GA，但不得宣稱演算法優勢；報告與校準須標 `budget_confounded`。
- 權重探索的結果不影響主要校準結論；它是另一條探索線。

### 為什麼不改門檻

11 位受試者的區間一定不穩定；如果看到結果才改門檻，後面的 coverage、width、CI 都會變成事後挑選。這份研究的價值，在於用固定的規則回答「這個區間現在能不能用」；不是把每個結果都包裝成成功。

---

## 使用者故事

### 聽眾／委員會

1. 作為一位非姿勢估計專家的審查委員，我希望在開場一分鐘內知道這份報告要回答什麼，以便判斷後面的數字是否相關。
2. 作為一位審查委員，我希望看到「為什麼平均誤差不足以支撐一個可信的步頻值」，以便理解校準的必要性。
3. 作為一位審查委員，我希望看到 80% 區間的命中人數、平均寬度與 exact 信賴區間，以便判斷結果是否達到預先設定的標準。
4. 作為一位審查委員，我希望看到逐人命中與未命中，以便知道結果不是被少數案例拉動。
5. 作為一位審查委員，我希望 negative、wide、not estimable 的結果被如實標示，以便信任報告的完整性。
6. 作為一位審查委員，我希望看到 90% 的取捨，以便理解「提高把握度」要付出多少寬度。
7. 作為一位審查委員，我希望看到權重探索的結果與事先寫好的比較規則，以便判斷它是不是事後挑選。
8. 作為一位臨床／研究夥伴，我希望報告不出現診斷、跌倒預測或治療建議，以便避免超出資料能支持的範圍。
9. 作為一位臨床／研究夥伴，我希望知道步頻的單位、聚合方式、參考系統、相機視角與 calibration 狀態，以便與其他量測比較。
10. 作為一位臨床／研究夥伴，我希望知道這份研究沒有外部驗證、沒有前瞻研究，以便不會過度解讀。

### 報告者

11. 作為報告者，我希望整份期末報告是 25 頁、10 分鐘的完整故事，而不是把舊簡報後面加幾頁。
12. 作為報告者，我希望三幕（初步做法與發現、診斷、調整後的做法與結果）有一條清楚的主線，以便聽眾知道為什麼要做校準。
13. 作為報告者，我希望每一頁都有 takeaway 與來源，以便排練時不會因為數字不一致而臨時改稿。
14. 作為報告者，我希望 90%、權重探索、風險條件式校準、跨相機與共同失效的細節放在備份與問答，以便主故事不被稀釋。
15. 作為報告者，我希望講稿是 570 秒、留 30 秒緩衝，並且有逐段秒數，以便在現場控制時間。
16. 作為報告者，我希望 Q&A 有短答與邊界句，以便被問到「這能不能臨床用」「為什麼只有 11 人」「為什麼權重沒有改善」時不會防禦或過度承諾。
17. 作為報告者，我希望簡報在 375px、768px、1024px、1440px 的預覽都不溢出，以便遠端或現場都能讀。
18. 作為報告者，我希望圖表有單位、座標軸、n 與文字摘要，以便非專家也能理解。

### 研究者／重現者

19. 作為一位研究者，我希望校準 artefact 有 run manifest（commit、config hash、input hash、uv.lock hash、seed），以便從 committed state 重跑。
20. 作為一位研究者，我希望共形分位數、覆蓋率、Clopper–Pearson 區間、寬度 bootstrap、權重格子搜尋、基因演算法、嵌套留一，都在 `src/` 有 typed interface 與測試，以便不是只有一次性的 notebook。
21. 作為一位研究者，我希望 88 段主要分析與 97 段靈敏度分析在檔名、manifest 與簡報標記上清楚分開，以便不會把靈敏度當主要結果。
22. 作為一位研究者，我希望主要估計器是固定的 Detectron，不重新訓練、不調參；加權程序才用真正的 jackknife+，並標示它是有 fitting 的探索性分析。
23. 作為一位研究者，我希望權重搜尋用嵌套留一受試者，held-out 受試者不進訓練；grid 與基因演算法用同一批 folds。
24. 作為一位研究者，我希望基因演算法的種子、族群大小、世代數、交配率、突變率、選擇方式都記錄在 config 與 manifest。
25. 作為一位研究者，我希望 80% 與 90% 的評估區間、部署區間、逐人結果都能從 artefact 重建，以便審查者檢查有限樣本修正。
26. 作為一位研究者，我希望 deck 的數字有 automated audit，以便最後一刻改結果時不會漏改某頁。
27. 作為一位研究者，我希望 PDF 與 PPTX 都由同一份資料生成，頁數一致、數字一致。
28. 作為一位研究者，我希望 final commit 的 `git_dirty=false`，以便報告的 commit hash 真的對應到跑出來的結果。

### 資料治理／隱私

29. 作為資料治理者，我希望 repo 與簡報都不含原始影片、frames、pose dumps、participant identifiers 或個別 skeleton，以便符合隱私邊界。
30. 作為未來維護者，我希望舊的 2026-12-02 期末報告不被合併、不被復活；目前的 23 頁版本被完整改寫成 25 頁版本，避免數字與說法互相矛盾。
31. 作為未來維護者，我希望「不做什麼」寫在 spec 裡，以便下一個迭代不會把步頻校準延伸成臨床宣稱。
32. 作為隱私審查者，我希望所有圖片都是 aggregate、synthetic 或已授權的公開圖，以便簡報不會暴露參與者。

---

## 實作決策

### D1. 研究定位與敘事

**決策：** 這是一份「校準研究」，不是「融合方法論文」，也不是「模型排名」。期末報告用三幕說故事：

1. **初步做法與發現**：三個模型與融合的點估計、模型排名不穩定、可靠度只能排序。
2. **診斷**：為什麼點估計不夠、為什麼 clip 層級的 coverage 不足、為什麼跨相機與共同失效是邊界。
3. **調整後的做法與結果**：受試者層級共形校準、80%／90% 區間、逐人結果、權重探索。

**理由：** 先前研究的負結果是這份研究的起點，不是要抹掉的失敗。三幕讓聽眾看到「問題在哪裡、我們怎麼改、改成什麼樣」，而不是一堆互不相關的技術結果。

**不可做：**

- 不用「第二次」「續集」「我們終於解決了」這種框架。
- 不把權重探索當成主要結論。
- 不把校準說成臨床驗證或外部驗證。
- 不把舊的 2026-12-02 期末報告混進新報告。

### D2. 資料與分析單位

**決策：**

- 只使用 TOAGA。Health&Gait 不進這次主要研究；它只有 AlphaPose、沒有 Detectron、沒有來源 RGB，不能測試以 Detectron 為主的校準方案。先前研究中的 Health&Gait 單模型附錄只作歷史脈絡，不當作這次的證據。
- 主要分析：88 個三個模型都 `ok` 的完整三元組、11 位受試者。這是與先前結果可直接接軌的 clip 集合。
- 靈敏度分析：97 個 Detectron 有結果的 clips、同樣 11 位受試者。它比 88 段多 9 個 clips；clip 集合與每位受試者的 clip 數不同，所以不能與 88 段直接比較，也不能當主要結果。
- 描述性背景：100 個 unique clips；只用來說明缺失與資料形狀，不用來做 coverage 或 calibration。
- 受試者層級估計：每位受試者先把 accepted clips 的步頻取中位數，得到一個受試者層級步頻；參考值是 Xsens 的受試者層級步頻。clip 層級只作描述，不用來膨脹信心。
- 缺失資料不補值、不插值、不刪除後假裝完整；每個 clip 集合的 n 與缺失原因都要報。

**理由：** 校準的單位必須和臨床／研究要報的單位一致。文獻與臨床要的是「這個人的步頻」，不是「某一個 clip 的步頻」；把同一位受試者的多個 clips 當獨立樣本，會讓區間看起來比實際窄。

**不可做：**

- 不用 100 段做三模型校準；12 段至少缺一個模型。
- 不把 97 段的較低誤差說成主要方法改善；它是不同的 clip 集合。
- 不把 clip 層級的覆蓋率說成受試者層級的覆蓋率。
- 不用 Health&Gait 補主要結果的洞。

### D3. 主要估計器與比較

**決策：**

- 主要估計器：**Detectron**。理由：目前受試者層級平均絕對誤差最低（1.235 步/分鐘）、worst-subject 2.956、模型固定且沒有在 TOAGA 上重新訓練，共形校準的假設最少。
- 次要比較：**P2**（可靠度加權融合，1.311 步/分鐘）。只用來對照，不當第二個主要估計器。
- 其他方法（AlphaPose、OpenPose、Mean3、Median3、Confidence-weighted）只作背景與動機，不進校準的主要結果。
- Oracle（1.148）是上限，不是可部署方法；不進方法排名或主要比較。

**理由：** 如果主要估計器本身是一個需要 fitting、調參、選門檻的融合方法，校準的結果會和融合的調參混在一起，無法說清楚「是校準有效，還是模型剛好挑對了」。Detectron 是固定模型，最適合先建立校準的基礎。

**不可做：**

- 不重新訓練 Detectron、不 fine-tune、不調合併參數。
- 不用 P2 當主要估計器來「救」融合結果。
- 不把 Oracle 當方法。
- 不把 Detectron 說成「冠軍」；它是這次的主要估計器。

### D4. 共形校準方法

**決策：**

- 使用 **受試者層級、留一受試者（leave-one-participant-out）的共形預測**。
- 主要估計器是固定模型，所以校準集合的殘差就是每位受試者的絕對誤差；對新受試者的區間是「點估計 ± q」，q 是絕對誤差的有限樣本分位數。
- 有限樣本修正：若校準集合有 m 個殘差，取 k = ⌈(m + 1) × (1 − α)⌉ 第小的殘差；若 k > m，區間 `not_estimable`，不用 max 假裝可以估計。
- **評估區間**：每次留一位受試者，用其他 10 人的殘差建立區間，m = 10；這是用來檢查 11 位受試者的命中與寬度。
- **部署區間**：用全部 11 人的殘差建立區間，m = 11；這是未來一位新受試者會拿到的區間。兩者要分開報告，不能混用。
- 80% 是主要（α = 0.2）；90% 是次要（α = 0.1）；95% 在 11 人下無法用這個方法估計（k > m），不報。
- 覆蓋率保證：固定模型在可交換性假設下，至少有 1 − α 的邊際覆蓋率；這是統計保證，不是臨床保證，也不保證場域轉移後仍成立。報告要寫出這個假設。
- 加權估計（有 fitting 的程序）用 **真正的 jackknife+（不是 CV+）**：對嵌套留一的全預測矩陣與留一殘差做共形區間；它的保證至少 1 − 2α，比固定模型弱，所以標示為探索性。
- 區間不截斷；若下界低於 0，照實顯示並在圖說註明，不靜默截到 0。

**理由：** 11 位受試者下，split conformal 會把 calibration set 切得太小；留一受試者可以讓 11 人都參與，且有限樣本修正清楚。固定模型用 LOO 共形最乾淨；有 fitting 的加權程序用真正的 jackknife+，但必須說清楚保證較弱。

**不可做：**

- 不做 clip 層級共形校準來假裝 n 很大。
- 不把殘差除以 clip 數或標準化後再校準；分析單位就是受試者。
- 不調 α、不調分位數、不在看到結果後改區間算法。
- 不把 95% 區間硬做出來；若 k > m，就說 `not_estimable`。
- 不把評估區間與部署區間混在一起報。
- 不把共形保證說成「未來 80% 的高齡者都一定落在區間內」；它是邊際、可交換性下的保證。

### D5. 成功標準與判定

**決策：**

- 80%：至少 9/11 命中，平均寬度 ≤ 5.0 步/分鐘。
- 90%：至少 10/11 命中，平均寬度 ≤ 8.0 步/分鐘。
- 命中人數以「留一評估區間」為準；部署區間另外報，不用來判斷成功。
- 平均寬度以「留一評估區間」的平均為準；同時報中位數、最小、最大。
- 8/11 寫「接近但未達 80%」；9/11 寫「達到 80% 的命中人數」；10/11 寫「達到 90% 的命中人數」。
- 若命中達標但寬度未達，判定 `supported_too_wide`，寫「校準有效，但區間太寬；限制是資料量與尾端誤差」。
- 若命中未達，判定 `coverage_below_target`，照實寫，不改主要輸出。
- 若資料不足或分位數無法估計，判定 `not_estimable`，寫清楚原因。
- 每個命中人數都要附 exact 95% 信賴區間（Clopper–Pearson），但判定用命中人數，不用信賴區間下限。

**理由：** 預先設定的門檻是為了避免事後挑選。11 位受試者的結果一定不穩定；如果看到結果才改門檻，後面的 coverage、width、CI 都會失去意義。

**不可做：**

- 不把 `supported_too_wide` 說成成功或失敗。
- 不把 8/11 說成「接近成功」或「80% 覆蓋」。
- 不把 90% 的通過說成 80% 也通過。
- 不把 97 段當主要結果。
- 不在看到結果後改 5.0、8.0、9/11、10/11。

### D6. 不確定性報告

**決策：**

- 命中人數的 uncertainty：**Clopper–Pearson exact 95% 信賴區間**。例如 9/11 的點估計是 81.8%，信賴區間會很寬；照實報。
- 平均寬度的 uncertainty：**受試者層級 bootstrap**，10,000 次重抽樣、固定種子 20261205、95% percentile 區間。重抽樣的單位是受試者，不是 clip。
- 共形保證：用一句話說明「在可交換性假設下，固定模型的邊際覆蓋率至少 1 − α」；不要把它和 observed coverage 的信賴區間混為一談。
- 不做 clip 層級 bootstrap；不把 11 位受試者當成 88 個獨立樣本。
- 如果 bootstrap 分布退化（所有寬度一樣），報點估計並註明。

**理由：** 11 位受試者的 coverage 是一個比例，最誠實的 uncertainty 是 exact binomial 區間；平均寬度是連續量，用受試者層級 bootstrap 比較合適。兩者都反映「這個 11 人樣本的不確定性」，不是「未來一定如此」。

**不可做：**

- 不用 clip 層級的 n 膨脹信心。
- 不把 observed coverage 的信賴區間說成共形保證。
- 不因為信賴區間很寬就不報；寬，正是這份研究的限制。

### D7. 風險條件式校準（次要）

**決策：**

- 用凍結的可靠度模型，取每位受試者 Detectron clips 的預測誤差中位數，作為風險分數。
- 以中位數分成低風險與高風險兩組；每組至少 5 位受試者才估計，否則 `not_estimable`。若中位數有並列，依 `participant_id` 排序切分，並在 artefact 記錄分組結果。
- 在每組內做留一受試者共形區間，報 80%／90% 的覆蓋率與寬度。
- 這是次要、描述性分析；沒有成功門檻，不改變主要結論。
- 若分組後區間更寬或無法估計，照實說「以 11 位受試者，風險條件式校準沒有提供更窄的區間」。
- 相機條件式校準不在這次範圍；跨相機與共同失效用既有的分層與 transport 結果，放在邊界頁。

**理由：** 風險條件式校準聽起來很合理，但 11 位受試者分成兩組後，每組只剩 5–6 人，共形分位數會非常粗。把它放次要，可以誠實展示「概念上想做，但資料不夠」，而不是假裝成功。

**不可做：**

- 不用風險分組來改主要 coverage 的判定。
- 不在分組後調門檻或換 α。
- 不把 5–6 人的分組結果說成有條件覆蓋保證。

### D8. 權重探索（次要探索）

**決策：**

- 三個模型的固定權重：AlphaPose、Detectron、OpenPose；每個權重非負、加總 100%、沒有截距、沒有固定加減分。
- 權重探索使用 88 個完整三元組；不使用 97 段，因為 97 段有 clips 缺 AlphaPose 或 OpenPose，三模型權重無法直接套用。加權估計的校準也用同一批 88 段、11 位受試者。
- 每個 clip 的加權步頻是三個模型步頻的加權平均；每位受試者再取 clips 的中位數；與 Detectron 用同一個受試者層級聚合。
- **格子搜尋（主要）：** 5% 間距，231 個候選；這是三個模型單純形的粗網格，足以覆蓋主要區域，也不會把訓練摺內的雜訊當成訊號。
- **1% 格子（參考）：** 5,151 個候選，只作敏感度參考，不當主要方法；用來檢查 5% 格子有沒有漏掉明顯更好的區域。
- **基因演算法（次要）：** 族群 40、世代 50、錦標賽選擇 3、算術交配率 0.9、突變率 0.1、菁英 2、5 個固定種子；初始化用 Dirichlet(1,1,1)。交配用兩個錦標賽勝者的算術混合；突變以 0.1 的尺度把子代往一個新的 Dirichlet(1,1,1) 方向移動，再重新歸一化到單純形。5 個種子各自完整搜尋，取訓練誤差最低者；同分時套用同一組凍結 tie-break（Detectron、AlphaPose、OpenPose），不挑對測試結果有利的種子。這些是集成學習權重搜尋的常見範圍；因為搜尋空間只有二維單純形，基因演算法不會比細格子更會窮舉，它的角色是獨立搜尋器與交叉檢查。
- **預算對齊檢查：** 另跑一個族群 21、世代 11、1 個種子的版本（每次 fold 230 次評估，和 5% 格子的 231 點相近，230 對 231），用來檢查基因演算法的優勢是不是只來自比較多的搜尋預算。它只降級「演算法優勢」的說法，不改變主要比較選出的方法；結果放備份與問答。
- **嵌套留一受試者：** 11 個 folds；每個 fold 用其他 10 位受試者選權重，被留下的受試者只用作測試；grid 與基因演算法用同一批 folds。
- ** tie-break：** 訓練誤差相同時，依序選 Detectron 權重較大、AlphaPose 權重較大、OpenPose 權重較小的候選；避免事後挑選。
- **比較規則：** 見「預先設定的成功標準」。基因演算法只有在樣本外平均改善至少 0.10 步/分鐘、且 95% 信賴區間下限大於 0 時，才可以說有探索性優勢；否則說沒有達到 GA 優勢門檻，選格子搜尋，並如實報觀察方向。若主要比較達到門檻、但預算對齊後優勢未達門檻，標記 `budget_confounded`，如實寫「優勢可能來自搜尋預算，不是演算法本身」。
- **加權估計的校準：** 用真正的 jackknife+：對每位受試者，使用每一個 fold 模型對他的預測，加上該 fold 的留一殘差，依有限樣本秩次組成區間；不是只拿對角線殘差做 CV。報 80%／90% 覆蓋率與寬度；標示探索性，並寫明保證至少 1 − 2α，且所選方法是事後選擇的描述。
- **artefact 角色：** canonical 檔名 `results/weight_exploration.json`，另有 manifest。只有在設計完整、搜尋協定與凍結版本一致、`git_dirty=false`、且 fold 重算吻合時才是 `artifact_role = canonical`、`claim_role = exploratory_secondary`；否則寫成 `failed_debug`，`claim_role = none`。
- 報告每個 fold 選出的權重；如果權重收斂到 Detectron 為主，照實說。

**理由：** 權重探索是使用者想嘗試的路線，但它不應該污染主要校準結論。固定權重、格子搜尋、嵌套留一、事先寫好的比較規則，可以讓結果即使沒有改善，也是一個乾淨的負結果；如果基因演算法贏了，預算對齊檢查可以防止把「搜尋比較久」誤認成「演算法比較好」。

**不可做：**

- 不加截距、不加固定加減分、不做 per-camera 或 per-participant 權重。
- 不讓基因演算法用不同的 folds 或不同的聚合方式。
- 不因為基因演算法贏了 0.03 就說有優勢。
- 不把權重探索的結果升為主要結論。
- 不把加權估計的 jackknife+ 說成 80% 或 90% 保證；它只保證至少 1 − 2α。

### D9. 最終報告結構

**決策：**

- 題目：**步頻量測的可信邊界**。
- 副標：**高齡者影片步頻分析的可重現性、不確定性與校準**。
- 一句話主軸：**視覺步頻量測的價值，不在於選出哪一個模型，而在於能否說清楚這個數字在什麼條件下可信、什麼時候應該停止報告。**
- 25 頁、570 秒（9:30），留 30 秒緩衝；實測排練目標 570–600 秒。
- 正式段落：研究主題（封面）、目錄、背景、動機、目的、方法、三幕、最終研究成果、結論、參考文獻、謝謝。
- 三幕頁數：初步做法與發現 3 頁、診斷 3 頁、調整後的做法與結果 4 頁，共 10 頁。
- 90% 結果放在調整後結果的逐人頁，作為緊湊的取捨面板；完整逐人表放備份與問答。
- 權重探索主故事 1 頁；格子搜尋、基因演算法、預算對齊、逐 fold 權重放備份與問答。
- 跨相機與共同失效主故事 1 頁；完整分層、transport、agreement 表放備份與問答。
- 「實務上的三個檢查」頁固定為：分析單位與 clip 集合、80% 區間與寬度、資料與場域邊界（沒有外部驗證、沒有臨床效度）。這三項是使用這個步頻數字前的最小檢查，不是新的評分系統。
- 風險條件式校準與 97 段靈敏度放備份與問答；主故事只提一句「這些是邊界，不是主要結果」。
- 期末報告以目前的 23 頁版本為底，完整改寫；不把 2026-12-02 的舊期末報告合併進來。
- 公開簡報只有兩份：先導提案與期末報告；不新增第三份。

**頁面計畫：**

| 頁 | 段落 | 內容 | 視覺 | 秒 |
|---:|---|---|---|---:|
| 1 | 研究主題 | 題目、副標、主軸、報告者、日期 | 封面相機示意圖 | 5 |
| 2 | 目錄 | 八個內容段落與起始頁 | 無 | 5 |
| 3 | 背景 | 高齡者步態與步頻的意義；不是診斷 | synthetic skeleton | 25 |
| 4 | 背景 | 從影片到步頻的流程與誤差來源 | pipeline diagram | 25 |
| 5 | 動機 | 同一個動作，不同模型給不同答案 | model disagreement | 25 |
| 6 | 動機 | 平均誤差會藏住個體與條件 | per-subject errors | 25 |
| 7 | 目的 | 從模型排名轉向可信邊界 | three-act map | 25 |
| 8 | 方法 | 資料、分析單位、評估範圍 | dataset readiness matrix | 25 |
| 9 | 方法 | 三幕研究設計與預先設定的判定 | three-act map | 25 |
| 10 | 三幕：初步做法與發現 | 三個模型與融合的點估計 | MAE dot plot | 25 |
| 11 | 三幕：初步做法與發現 | 排名不穩定，差距小於不確定性 | per-subject errors | 25 |
| 12 | 三幕：初步做法與發現 | 可靠度能排序，但不能保證 | reliability ranking＋calibration bins | 25 |
| 13 | 三幕：診斷 | 三個瓶頸：排名、覆蓋率、共同失效 | coverage curve | 25 |
| 14 | 三幕：診斷 | 跨相機與共同失效的邊界 | transport dumbbell＋agreement scatter | 25 |
| 15 | 三幕：診斷 | 問題收斂：可信邊界 | trust boundary | 25 |
| 16 | 三幕：調整後的做法與結果 | 校準設計：輪流當考官 | calibration LOO diagram | 35 |
| 17 | 三幕：調整後的做法與結果 | 80% 校準結果：命中與寬度 | calibration intervals 80 | 35 |
| 18 | 三幕：調整後的做法與結果 | 逐人結果與 90% 的取捨 | per-participant calibration＋trade-off | 25 |
| 19 | 三幕：調整後的做法與結果 | 權重探索：格子搜尋與基因演算法 | weight simplex＋OOF comparison | 20 |
| 20 | 最終研究成果 | 解決了什麼：從點到區間 | calibration intervals 80 | 30 |
| 21 | 最終研究成果 | 還沒解決什麼：資料與場域邊界 | readiness matrix＋coverage curve | 30 |
| 22 | 最終研究成果 | 實務上的三個檢查 | trust checklist | 25 |
| 23 | 結論 | 三句話帶走 | trust boundary | 25 |
| 24 | 參考文獻 | 關鍵文獻與 provenance | provenance manifest | 5 |
| 25 | 謝謝 | 謝謝與問答 | 無 | 5 |

**合計：** 25 頁、570 秒（9:30）＋30 秒緩衝。

> 表格中的三個「三幕：…」列屬於同一個「三幕」段落，不計為三個獨立段落；deck 的 `SECTION_ORDER` 仍是 11 個段落（封面、目錄、背景、動機、目的、方法、三幕、最終研究成果、結論、參考文獻、謝謝）。三幕內部的三個幕只用頁面標籤區分。

**理由：** 10 分鐘的風險不是內容不足，而是內容太多、沒有主線。把 90%、權重、風險條件式、跨相機的細節放備份，可以讓主故事停留在「為什麼需要區間、區間結果如何、什麼時候停止報告」。

**不可做：**

- 不把 25 頁當成硬湊；每一頁都要有存在的理由。
- 不把備份的細節塞進主故事。
- 不在結論或參考文獻頁引入新數字。
- 不把舊的 2026-12-02 期末報告的數字或說法混進來。
- 不用「第二次」「續集」「我們終於成功了」這種框架。

### D10. 語言與術語

**決策：**

- 簡報、文件、圖表、圖說、程式註解與 docstring：以**台灣繁體中文**為主。
- 程式識別字、API、檔名、欄位名、commit subject：保持英文，避免破壞工具鏈。
- 舊的程式內部代碼（例如舊 artefact 的 gate code）保留不動，但**文件與簡報不使用 G1／G2／G3／G4 這類縮寫**；改用「整體精度門檻」「選擇性輸出門檻」「共同失效門檻」「可靠度排序門檻」等中文名稱。
- 單位：書面與簡報用「步/分鐘」；程式欄位用 `_steps_min`。第一次出現時可以寫「步/分鐘（steps/min）」。
- 統計術語第一次出現時用中文加英文括號，例如「共形預測（conformal prediction）」「覆蓋率（coverage）」「克洛珀–皮爾森區間（Clopper–Pearson interval）」；之後用中文。
- 不用「第二次」來製造續集感；用「本次校準研究」「這一版」「調整後的做法」。
- 不用「我們的模型勝出」「顯著優於」這類沒有資料支撐的句子。
- 不用診斷、跌倒預測、治療建議、臨床決策等字眼；邊界句可以說「這不是診斷工具」。
- 更新 `.opencode/prompts/rules-and-conventions.md` 的語言政策，讓「給人看的繁體中文、給機器看的英文」成為 repo 的長期規則；重建 `AGENTS.md`。這是一個小型文件 ticket，不是研究主線。
- 歷史文件（例如 2026-11-18 的先導提案、舊 spec／tickets）不 retroactively 翻譯；新寫或改寫的文件、簡報、圖表、註解才適用新政策。

**理由：** 使用者要的是一個連貫的中文故事，不是中英文夾雜的技術拼貼。把「給人看的」與「給機器看的」分開，可以同時滿足可讀性與可維護性。

**不可做：**

- 不把程式識別字、檔名、API 改成中文。
- 不在簡報用 G1／G2／G3／G4 或大量英文縮寫。
- 不把「calibration」「coverage」整頁照抄成英文；第一次出現時用中文解釋。
- 不翻譯歷史 archive 來假裝全 repo 都是中文。

### D11. 報告資料契約

**決策：**

- 在 typed report data 新增兩個面板：
  - `calibration`：88 段主要、97 段靈敏度、80%／90%、逐人區間、評估區間、部署區間、判定。
  - `weights`：格子搜尋、基因演算法、預算對齊、樣本外誤差、比較信賴區間、加權估計的校準。
- 新增段落順序：封面、目錄、背景、動機、目的、方法、三幕、最終研究成果、結論、參考文獻、謝謝。移除獨立的「研究限制」段落；限制內容放進「最終研究成果」與「結論」。
- `SECTION_ORDER`、`SECTION_TITLES`、`CANONICAL_DECK_LAYOUT`、`CANONICAL_PAGE_PLAN`、`DeckPagePlan` 都要更新為 11 個段落、25 頁。
- `deck_numbers.json` 仍是唯一數字來源；每個新數字都要記錄來源 artefact、run_id、欄位路徑、SHA256。找不到來源就 fail，不產生預設數字。
- 簡報頁面只讀 `deck_numbers.json`，不直接讀 raw results；不硬編碼測量值。
- 講稿只透過 report 的 `number_text` 取數字；講稿與簡報使用同一份 `deck_numbers.json`。
- 如果 canonical artefact 的 `git_dirty=true`、design incomplete、或必要欄位缺失，builder fail；不可產生「看起來完整」的 deck。
- 新增的 `ReportData` 欄位要能被 `report_to_payload`／`report_from_payload` 往返，並有 fixture 測試。

**理由：** 舊 deck 的硬編碼數字與手動圖表是先前被批評的原因之一。新的校準結果有很多小數字（命中人數、寬度、CI、權重），如果沒有單一來源，最後一定會出現簡報與 artefact 不一致。

**不可做：**

- 不在 `deck.py` 直接寫 coverage、width、MAE 或權重數字。
- 不把 88 段與 97 段的數字混在同一個 key。
- 不讓 missing artefact 退回舊數字。
- 不手動編輯 `deck_numbers.json`。

### D12. 視覺與圖表

**決策：**

新增以下視覺，全部由 canonical／exploratory artefact 或 synthetic fixture 產生，並登記在 `visual_assets.json`：

| 視覺 id | 內容 | 來源 | 隱私 |
|---|---|---|---|
| `three_act_map` | 三幕研究設計流程圖：初步發現→診斷→調整 | 設計圖，synthetic | 安全 |
| `calibration_loo_diagram` | 11 人輪流當考官：留一人、用其他 10 人定寬度 | 設計圖，synthetic | 安全 |
| `calibration_intervals_80` | 11 位受試者的點估計、80% 區間、參考值；命中／未命中 | `calibration.json` | aggregate |
| `calibration_per_participant` | 逐人誤差與區間寬度，排序顯示 | `calibration.json` | aggregate |
| `calibration_tradeoff_80_90` | 80% 與 90% 的覆蓋率／寬度取捨 | `calibration.json` | aggregate |
| `weight_simplex_grid` | 三模型單純形上的格子搜尋誤差與選中權重 | `weight_exploration.json` | aggregate |
| `weight_oof_comparison` | Detectron、格子搜尋、基因演算法的逐人樣本外誤差 | `weight_exploration.json` | aggregate |
| `trust_boundary` | 點估計→區間→停止報告的邊界圖 | 設計圖，synthetic | 安全 |

既有視覺可重複使用：`mae_dot_plot`、`per_subject_errors`、`reliability_ranking`、`calibration_bins`、`coverage_curve`、`transport_dumbbell`、`agreement_scatter`、`dataset_readiness_matrix`、`trust_checklist`、`provenance_manifest`、`pipeline_diagram`、`model_disagreement`、`synthetic_skeleton`、`cover_camera_view`。

**圖表規則：**

- 每張圖都要有：單位、座標軸標籤、n、資料來源、一句話 takeaway。
- 每張圖都要有 alt text，描述趨勢與關鍵數字，不是「一張圖」。
- 資料頁的視覺至少占 40% 面積；首頁、目錄、尾頁不強制。
- 不用 3D、裝飾性 gradient、bokeh blob、浮水印。
- 顏色只輔助，不能只靠顏色傳達命中／未命中或風險；要加文字、形狀或直接標註。
- 不用真實參與者影片、frames、臉部、可識別背景、個別真實 skeleton、pose dumps。
- 需要示意圖時用 synthetic skeleton 或 abstract diagram，標示「illustrative，非參與者資料」。
- 圖表數字必須與 `deck_numbers.json` 一致；以 deck numbers 為準。

**理由：** 這份研究的主結果是「區間」，視覺必須讓聽眾一眼看到點估計、區間、參考值、命中與未命中；這比再放一張 bar chart 更有說服力。隱私邊界不能為了視覺效果而放寬。

**不可做：**

- 不貼真實參與者影像。
- 不用沒有來源、沒有授權、沒有 alt text 的圖片。
- 不用圖表暗示不存在的顯著性。
- 不用顏色單獨表示 quality flag。

### D13. 可重現性與 provenance

**決策：**

- 新增 canonical artefact `calibration.json`：88 段主要、97 段靈敏度、80%／90%、逐人區間、評估／部署區間、風險條件式、判定；另有 manifest。
- 新增 canonical artefact `weight_exploration.json`：格子搜尋、基因演算法、預算對齊、嵌套留一、比較、加權估計校準；另有 manifest。`artifact_role = canonical`、`claim_role = exploratory_secondary`。canonical 檔名固定為 `results/weight_exploration.json`；dirty、協定不符或重算不吻合的 run 寫到 `results/weight_exploration.failed.json`，且 `claim_role = none`。
- 每個 run 的 manifest 要記錄：git commit、`git_dirty`、config hash、input SHA256、uv.lock SHA256、run_id、created_at、output SHA256。
- 固定種子：calibration bootstrap 20261205；GA 種子 20261205–20261209；預算對齊種子 20261205；weight bootstrap 10,000 次、種子 20261205；grid 與 folds 是確定性的。
- canonical run 必須 `git_dirty=false`；若在 dirty state 產生，重跑或標 exploratory。
- 最終 deck 的 manifest 要記錄 report、visuals、speaker script 的 hash；PDF 與 PPTX 頁數一致。
- README 要能從 clean checkout 重跑：run calibration、run weight exploration、build report data、build visuals、build speaker script、build deck。
- 不接受手動編輯 result JSON、手動截圖、或「上次跑出來是這樣」的口頭數字。
- 舊的 internal／reliability／fusion／transport 等 artefact 保持 canonical，新的 calibration artefact 引用它們的 run_id 與 hash。

**理由：** 校準結果比點估計更容易被質疑「是不是調出來的」；完整的 provenance、固定種子、manifest 是唯一能讓審查者重跑的辦法。

**不可做：**

- 不把 `git_dirty=true` 的結果放進 final deck。
- 不手動改 coverage 或 width。
- 不把 exploratory 的權重結果標成 canonical claim。
- 不覆蓋舊的 raw data 或 participant 資料。

### D14. QA 與數字審計

**決策：**

- **頁數與段落：** 25 頁；11 個段落齊全；目錄頁碼與實際起始頁一致；PDF 與 PPTX 頁數一致。
- **placeholder／溢出：** 無 TODO、TBD、XX、lorem；無空文字框；文字不溢出；無意外水平滾動。
- **數字審計：** 抽取 PPTX 文字，檢查 88、97、11、9/11、10/11、8/11、5.0、8.0、coverage、width、CI、OOF MAE、權重差異、判定，全部與 `deck_numbers.json` 一致；未知數字要進 whitelist 或修正。
- **校準 parity：** 88 段 Detectron 的逐人估計與 `internal.json` 的 subject errors 一致；97 段的 clip 集合與 `fusion.json`／`reliability.json` 一致；缺失 clip 的排除有記錄。
- **權重 parity：** 格子搜尋的樣本外誤差可從 artefact 重算；基因演算法用固定種子可重現；held-out 受試者不在訓練；grid 與 GA 用同一批 folds。
- **講稿審計：** 570 秒；段落秒數加總正確；Q&A 至少 12 題；邊界句存在；沒有 G1／G2／G3／G4；沒有「第二次」；沒有未支撐的臨床宣稱。
- **術語審計：** 掃描 G1／G2／G3／G4、S1／S2、T1／T2／T3（文件與簡報）；掃描「第二次」「our method outperforms」「diagnosis」「fall prediction」「treatment」；命中時人工判斷是邊界句還是宣稱。
- **視覺審計：** 每個內容頁有視覺；registry 完整；檔案存在、解析度足夠；每張圖有圖說、來源、alt text；無可識別影像；synthetic 有標示。
- **可讀性：** body ≥18pt、title ≥28pt、footnote ≥12pt；高對比；tabular numbers；375／768／1024／1440 預覽無重疊、裁切、意外水平滾動。
- **隱私：** `node scripts/check-tracked-secrets.cjs` 通過；staging 沒有 participant data、影片、frames、pose dumps。

**理由：** 校準結果有很多小數字，最後一刻改一個 coverage 或 width 很容易漏改另一頁；自動化審計比人工校對可靠。

**不可做：**

- 不讓 QA 只檢查頁數，不檢查數字。
- 不把 `git_dirty=true` 的 artefact 放進 deck。
- 不把 97 段的數字標成主要結果。
- 不把 `supported_too_wide` 寫成 `supported`。

### D15. 範圍控制與 fallback

**Must（必須）：**

- 88 段主要校準與 97 段靈敏度，含 80%／90% 的命中、寬度、CI、逐人結果、部署區間、判定。
- 權重探索：格子搜尋、基因演算法、嵌套留一、比較規則、加權估計校準。
- Canonical calibration artefact 與 exploratory weight artefact，含 manifest 與 `git_dirty=false`。
- 25 頁期末報告、10 分鐘講稿、Q&A、visual registry、deck QA。
- 文件同步：README、spec、tickets、references、CONTEXT（若需要）、語言政策與 `AGENTS.md`。

**Should（應該）：**

- 風險條件式校準。
- 1% 格子參考。
- 基因演算法預算對齊檢查。
- 跨相機、共同失效、97 段的備份細節。

**Optional（可選）：**

- 額外圖表、Q&A 擴充、更多敏感度分析。

**Fallback：**

- 80% 太寬 → `supported_too_wide`；照實寫「校準有效，但區間太寬；限制是資料量與尾端誤差」；不改門檻。
- 80% 命中不足 → `coverage_below_target`；照實寫；不改成 90% 當主要。
- 97 段比 88 段好 → 明寫 clip 集合不同；97 只作靈敏度。
- 權重沒有改善 → 照實寫負結果；選最簡單的 Detectron／格子搜尋；不放寬比較規則。
- 基因演算法贏過格子 → 套用事先規則；加做預算對齊；不宣稱演算法優越。
- 25 頁太擠 → 砍 Should／Optional；保主要校準結果與 570 秒。
- 實測超過 600 秒 → 砍背景與權重細節；保主要結果。
- 視覺 QA 失敗 → 用表格替代；不手改數字。
- 隱私風險 → 只用 aggregate／synthetic；跑 secrets scan。
- 數字不一致 → 回到 `deck_numbers.json` 修；不手動改 PPTX。

**優先順序：** 主要校準結果 > 三幕敘事 > 權重探索 > 風險條件式 > 額外視覺。任何取捨都不能犧牲「不移動門檻、不隱藏負結果」的原則。

### D16. 公開交付物與舊檔處理

**決策：**

- 公開簡報只有兩份：
  1. `docs/proposal-2026-11-18/先導提案_2026-11-18.pptx`（保留，不覆蓋）。
  2. `results/deck/期末報告_2026-12-09.pptx`（直接覆蓋目前的 23 頁版本）。
- `results/deck/期末報告_2026-12-09.pdf` 同步覆蓋。
- `docs/proposal-2026-11-18/期末報告_2026-12-02.pptx`／`.pdf` 是歷史檔案；不合併、不復活、不當目前承諾。
- `docs/proposal-2026-11-18/簡報_2026-11-18.pptx` 是先導提案的歷史檔名／版本，與 `先導提案_2026-11-18.pptx` 同為 20 頁；不新增第三份內容，也不把它當目前交付物。
- 目前的 23 頁 deck 直接覆蓋，不另存 archive copy；PPTX／PDF 本來就被 gitignore，builder、manifest、deck numbers 才進版控。
- 如果最終報告日期變更，更新 `DEFAULT_IDENTITY` 的 `presentation_date` 與 `--basename`；不要留下舊日期的副本當「備份」。
- README 更新：公開交付物是兩份簡報；期末報告是 25 頁、10 分鐘；重跑指令包含 calibration、weight exploration、report data、visuals、speaker script、deck。

**理由：** 使用者明確要求 repo 只有兩份公開簡報，而且期末報告是「前面診斷＋這次校準」的完整故事，不是第三份 deck。直接覆蓋可以避免舊數字與新數字同時存在。

**不可做：**

- 不新增第三份公開簡報。
- 不合併 2026-12-02 的舊期末報告。
- 不把舊 deck 留在 `results/deck/` 當「備份」。
- 不把 PPTX／PDF commit 進 repo。

---

## 測試決策

### 測試 seam

優先使用現有 public seams，不新增平行 pipeline：

1. **Evaluation seam：** 既有的 `build_units`、`compute_metrics`、bootstrap；新增一個公開的受試者估計函數，讓 calibration 與 weights 共用同樣的聚合，不重複實作中位數邏輯。
2. **Calibration seam：** 純函數的共形分位數、留一區間、覆蓋率摘要、Clopper–Pearson 區間、受試者層級寬度 bootstrap、風險條件式分組。
3. **Weights seam：** 單純形格子產生、基因演算法搜尋、加權受試者估計、嵌套留一、grid 與 GA 的配對比較。
4. **Report seam：** `ReportData` 新欄位、`build_report_data`、`report_to_payload`／`report_from_payload`、TOC 頁碼。
5. **Deck seam：** `build_slide_plan`、`build_deck`、`audit_deck`、`audit_pdf_sections`；25 頁與段落標題。
6. **Speaker script seam：** `build_speaker_script`、`estimate_seconds`、`audit_script`、`check_rehearsal`；570 秒與 570–600 秒實測。
7. **Visual seam：** `build_visual_assets`、`validate_registry_for_report`；新圖表、alt text、隱私標記。

### 單元測試

- **共形分位數：** 用手算的殘差序列（例如 0–10）測有限樣本修正；m = 10、α = 0.2 → 第 9 小；m = 11、α = 0.1 → 第 11 小；k > m → `not_estimable`。
- **留一區間：** 11 位受試者、已知殘差；確認每位受試者用其他 10 人建立區間、命中／未命中計數、平均寬度；確認評估區間與部署區間不同。
- **Clopper–Pearson：** 9/11、10/11、8/11 的 exact 95% 區間；expected values 用獨立表格或手算，不從 implementation 反推。
- **覆蓋率摘要：** 命中人數、比例、CI、平均／中位／最小／最大寬度、判定。
- **判定邏輯：** `supported`、`supported_too_wide`、`coverage_below_target`、`not_estimable`；8/11 的文案。
- **風險條件式：** 11 個風險分數、中位數分組、每組 5–6 人；<5 人 → `not_estimable`；分組後覆蓋率與寬度。
- **格子搜尋：** 3 模型、step 0.5 → 6 個候選；每個權重非負、加總 1；tie-break 固定；5% 與 1% 的候選數。
- **基因演算法：** 同一個種子 → 同一個結果；權重加總 1；fitness 不變差；預算對齊設定。
- **嵌套留一：** 11 個 folds；held-out 受試者不在訓練；grid 與 GA 用同一批 folds。
- **加權估計：** 小型 fixture、手算加權平均與中位數；expected error 由手算給定。
- **比較規則：** GA 比 grid 好 0.2、CI 不含 0 → 有探索性優勢；好 0.05 → 沒有；CI 含 0 → 沒有。
- **報告資料：** 新段落、25 頁、TOC、新數字；缺 calibration artefact → fail；dirty artefact → fail；88／97 混用 → fail。
- **Deck QA：** 25 頁、11 段落、目錄頁碼、無 placeholder、無溢出、PDF／PPTX 頁數一致；數字審計抓到錯的 coverage。
- **講稿：** 570 秒、段落秒數加總、Q&A 12 題、邊界句、沒有 G 代碼；實測 570–600 秒通過，<570 或 >600 fail。
- **視覺：** 新圖表 registry、alt text、synthetic 標記、缺檔案 fail。

### Golden／fixture

- 使用 synthetic 11 位受試者的 calibration fixture；expected coverage／width 由手算給定，不從 implementation 反推。
- 使用 synthetic 3 模型、2–3 位受試者的 weights fixture；expected grid／GA 行為與加權估計由手算給定。
- Deck QA 用一個小型 `ReportData` fixture，不依賴完整 deck 真實內容；確保 CI 可以在沒有資料的情況下跑。
- 不把 exploratory notebook 的數字寫進 test expected；測試 expected 必須來自手算、公認公式或 reviewed fixture。

### 驗證指令

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
node scripts/build-agents-md.cjs
node scripts/check-tracked-secrets.cjs
git status --short
```

簡報與 PDF 的 QA 指令由 deck ticket 定義；至少包含頁數、placeholder、PDF render、數字審計、視覺 registry。

### 不做

- 不 mock internal stages 來測 integration；在 public seam 測。
- 不測 private helper 的實作細節；測行為與輸出。
- 不把 exploratory 數字當 test expected。
- 不為了讓測試通過而調門檻或放寬 tolerance。
- 不把 97 段與 88 段的 fixture 混用。

---

## 不在範圍內

- 新的姿勢估計模型、模型訓練、fine-tuning、新的融合架構。
- 重新設計 P2、調整 ridge alpha、增加可靠度特徵、改 common-mode 門檻。
- Health&Gait 的主要研究；它只有 AlphaPose、沒有 Detectron、沒有來源 RGB，不能測試這次的校準方案。
- 真正的 external multi-model validation；沒有可用的外部多模型資料集。
- 相機 calibration、透視校正、像素到公尺的轉換、speed／stride length／step width 等空間指標。
- 臨床效度、診斷、跌倒預測、治療效果、cost-effectiveness、任何 clinical outcome。
- 前瞻研究、test–retest、inter-rater reliability、multi-site validation。
- 輔助器具分層、tracking 品質分析、occlusion 標註。
- 95% 區間；11 人下 k > m，這個方法無法估計。
- 截距、固定加減分、per-camera 權重、per-participant 權重。
- Web UI、互動式 dashboard、即時推論。
- 把舊的 2026-12-02 期末報告合併進來，或新增第三份公開簡報。
- 把歷史文件全部 retroactively 翻成中文。
- 在看到結果後移動成功門檻。

---

## 補充說明

### 已知證據錨點（給實作與 QA 對照）

以下數字是目前 canonical 或已標示 exploratory 的錨點；**spec 不重新調參**。簡報只能使用 canonical 數字；exploratory 數字只能作為設計參考，不能直接放進 final deck。

| 錨點 | 數值 | 來源／狀態 |
|---|---|---|
| TOAGA pose files | 394；383 cadence-ok；11 `no_periodicity` | `pipeline_parity.json`；canonical |
| TOAGA participants | 14 released；11 with Xsens；3 without reference | `reliability.json`／Table1；canonical |
| Analysis set | 100 unique clips；287 model-clip rows；88 complete triples；11 subjects | `internal.json`；canonical |
| Detectron availability | 97 clips；11 participants | `fusion.json`；canonical |
| Model MAE（subject-level, 88 clips） | Detectron 1.235；P2 1.311；Median3 1.324；AlphaPose 1.777；Mean3 4.339；Confidence-weighted 5.210；OpenPose 9.926；Oracle 1.148 | `internal.json`；canonical |
| Worst-subject MAE | Detectron 2.956；P2 2.956；AlphaPose 4.615；Median3 4.001；OpenPose 28.571 | `internal.json`；canonical |
| P2 vs Detectron | MAE diff +0.076；0 wins／10 ties／1 loss；Wilcoxon p=1.0 | `internal.json`／`head_to_head`；canonical |
| Reliability | overall ρ=0.366（subject-clustered 95% CI 0.256–0.488）；within-subject ρ=0.606；排序有訊號，但 CI 跨門檻 | `internal.json`／`reliability.json`；canonical |
| Coverage（舊的 clip 層級選擇性預測） | 80% target；retained 58/100；primary 53/100（9 subjects；排除 2 位，18.2% subject exclusion）；選擇性誤差門檻 not estimable | `internal.json`；canonical |
| False confidence | 1/1；rate 1.0；threshold 5 步/分鐘；ESS≥2 | `internal.json`；canonical |
| Stress | 35 conditions；P2 0.975–4.990；`jitter_4` 4.990、`window_shift_p1p0` 3.541、`missing_60` 2.423；top method changed 12/35；Detectron top 24/35；P2 top 7/35；P2 mean rank 2.0／worst 3.5 | `stress_pose.json`；canonical |
| Cross-camera transport | 88 complete triples、44 top／44 bottom；排序檢查 ρ=−0.04；覆蓋率檢查 62.5%；整體 not supported | `transport.json`；canonical |
| Common-mode | 1 case | `agreement.json`；canonical |
| Health&Gait | 29 participants、200 clips、57 participant×speed、41 usable；MAE 20.9、bias +11.4、r=0.23；38/41 units <40 歲 | archived pilot；**只作歷史 single-model portability，不進這次主要研究** |

### 先前分支文件（已收錄）

前一個研究在 `feat/cadence-trustworthiness`，已完整合併到 `main`（PR #1，merge commit `bc56b64`）；本分支從 `main` 開出，因此以下文件已在新分支內，不需要複製或重貼：

- `.scratch/cadence-trustworthiness/spec.md` — 前一個研究的 spec。
- `.scratch/cadence-trustworthiness/issues/01-cross-camera-transport.md` 到 `10-health-gait-appendix.md` — 10 張 tickets，全部 `completed`。
- `docs/external-transport-protocol.md`、`docs/health-gait-appendix.md`、`docs/qa.md`、`docs/speaker-script.md` — 前一個研究的文件。
- `results/internal.json`、`results/reliability.json`、`results/fusion.json`、`results/transport.json`、`results/agreement.json`、`results/camera_stratified.json`、`results/stress_pose.json`、`results/window_sweep.json`、`results/pipeline_parity.json` 及其 manifest — canonical 或 exploratory artefacts。
- `docs/proposal-2026-11-18/` — 先導提案、舊期末報告與歷史文件。

新 spec 只新增校準與權重探索，不覆蓋、不改寫前一個研究的 canonical artefacts；新的 calibration／weight artefacts 會引用它們的 `run_id` 與 hash。

### 設計期可行性檢查（不是 final result）

以下數字是設計期的唯讀檢查，用來讓實作與 QA 知道結果可能落在哪裡；**不是 final result**，也不能放進簡報。final 由 canonical pipeline 產生。

| 檢查 | 80% | 90% | 備註 |
|---|---|---|---|
| 88 段（聚合為 11 人）Detectron 留一 | 9/11 命中；平均寬度 5.49 | 10/11 命中；平均寬度 5.91 | 80% 寬度可能略高於 5.0；90% 可能通過 8.0 |
| 97 段（聚合為 11 人）Detectron 留一 | 9/11 命中；平均寬度 3.83 | 10/11 命中；平均寬度 5.74 | clip 集合不同；不能與 88 段直接比較 |
| 5% 格子、嵌套留一 | 樣本外平均誤差約 1.29 | — | 選中權重多為 AlphaPose 20%／Detectron 80%／OpenPose 0%；比 Detectron 1.235 差 |
| 10% 格子、嵌套留一 | 樣本外平均誤差約 1.273 | — | 較粗的格子因雜訊略好，說明解析度不是主要問題 |

**解讀：**

- 88 段的 80% 很可能「命中達標、寬度略超標」，也就是 `supported_too_wide`；這正是為什麼要先寫好判定，不看到結果才改門檻。
- 90% 可能通過它的次要門檻；但不能因此說 80% 也成功。
- 97 段的區間較窄，是因為多 9 個 clips 改變了受試者層級中位數與殘差尾端；這是靈敏度，不是主要成功。
- 5% 格子的樣本外誤差比 Detectron 差；權重探索很可能是一個乾淨的負結果。這不是壞事：它回答「調整權重會不會更好」，答案是「在這 11 人身上沒有」。
- 這些數字可能因 canonical 實作的 tie-break、clip 過濾、bootstrap 而略有差異；final 以 artefact 為準。

### 風險與 fallback

| 風險 | 影響 | 對策 |
|---|---|---|
| 80% 寬度超過 5.0 | 主要結果太寬 | 照實寫 `supported_too_wide`；不改門檻；把 90% 當次要取捨 |
| 80% 命中低於 9/11 | 主要結果未達 | 照實寫 `coverage_below_target`；不改成 90% 當主要 |
| 97 段比 88 段好 | 被誤讀為主要成功 | 明寫 clip 集合不同；97 只作靈敏度 |
| 權重沒有改善 | 探索性負結果 | 照實寫；選最簡單的 Detectron／格子搜尋；不放寬比較規則 |
| 基因演算法贏過格子 | 可能只是搜尋預算 | 套用事先規則；加做預算對齊；不宣稱方法優越 |
| 25 頁太擠 | 文字溢出、語速太快 | 砍 Should／Optional；保主要校準結果；570 秒 |
| 實測超過 600 秒 | 超時 | 砍背景與權重細節；保主要結果 |
| 視覺 QA 失敗 | 不能出 deck | 用表格替代；不手改數字 |
| 隱私風險 | 不能分享 | 只用 aggregate／synthetic；跑 secrets scan |
| 數字不一致 | 審查者不信任 | `deck_numbers.json` 單一來源＋QA audit；final commit clean |
| 把 calibration 說成臨床驗證 | 研究誠信受損 | 明寫 statistical guarantee、not clinical；邊界句固定 |
| 把 90% 說成 80% | 誤導 | 主要／次要分開；不因 90% 通過就說 80% 通過 |

### 開放決策（本次已鎖定）

1. **Feature slug／branch／spec 位置：** `cadence-calibration`／`feat/cadence-calibration`／`.scratch/cadence-calibration/spec.md`。
2. **公開輸出的檔名與日期：** 直接覆蓋 `期末報告_2026-12-09.pptx`／`.pdf`；不另存 archive。
3. **90% 的位置：** 主故事放逐人頁的緊湊取捨面板；完整表放備份與問答。
4. **風險條件式校準：** 以可靠度分數中位數分組；每組至少 5 人；次要、備份。
5. **格子搜尋間距：** 5% 主要（231 點）；1% 參考（5,151 點）。
6. **基因演算法參數：** 族群 40、世代 50、錦標賽 3、交配 0.9、突變 0.1、菁英 2、5 個固定種子；預算對齊版本族群 21、世代 11、1 個種子。
7. **Grid tie-break：** Detectron 權重較大 → AlphaPose 權重較大 → OpenPose 權重較小。
8. **Coverage uncertainty：** Clopper–Pearson exact 95%；平均寬度用受試者層級 bootstrap 10,000 次、種子 20261205、95% percentile。
9. **權重 artefact 角色：** `artifact_role = canonical`、`claim_role = exploratory_secondary`。
10. **語言範圍：** 新寫或改寫的文件、簡報、圖表、註解用台灣繁體中文；程式識別字、API、檔名、commit subject 保持英文；歷史 archive 不 retroactively 翻譯。
11. **頁面內容與圖表清單：** 見 D9 與 D12；由 deck ticket 落實。

### 名詞

- **步頻（cadence）：** 步/分鐘；不是 strides/min。文中所有 cadence 數字都是步/分鐘。
- **受試者層級估計：** 每位受試者先取 accepted clips 的中位數，再進行校準與評估。
- **完整三元組：** 同一個 unique clip 在三個模型都有 `ok` 步頻；這次是 88 個 clips、11 位受試者。
- **共形預測（conformal prediction）：** 用過去的誤差分位數，為新的預測建立有覆蓋率保證的區間。
- **80% 區間：** 在可交換性假設下，新受試者的真實步頻有至少 80% 的邊際機率落在區間內；不是臨床保證。
- **90% 區間：** 同上，把握度 90%；這次是次要輸出。
- **覆蓋率（coverage）：** 11 位受試者中，真實步頻落在區間內的人數比例；這次的 primary 是 88 段的留一評估。
- **區間寬度：** 區間上界減下界的步/分鐘；平均寬度是 11 位受試者留一區間的平均。
- **評估區間 vs 部署區間：** 評估區間用其他 10 人建立，用來檢查 11 人；部署區間用全部 11 人建立，是未來新受試者會拿到的區間。
- **停止報告：** 當區間太寬或無法估計時，不輸出點估計；它是區間的應用，不是新的分類器。
- **權重探索：** 三個模型固定權重的探索；非負、加總 100%、無截距。
- **格子搜尋（grid search）：** 在單純形上以固定間距枚舉權重；這次 5% 主要、1% 參考。
- **基因演算法（genetic algorithm）：** 用選擇、交配、突變搜尋權重；這次是次要探索。
- **預算對齊檢查：** 用和格子搜尋相近的評估次數重跑基因演算法，檢查優勢是不是來自搜尋預算。
- **風險條件式校準：** 依可靠度分數分組後，分別做共形區間；這次是次要、描述性。
- **靈敏度分析：** 97 段 Detectron 可用 clips 的重跑；不是主要結果。
- **可交換性（exchangeability）：** 共形保證的假設；11 位受試者與未來受試者被視為可交換。場域轉移後不一定成立。
- **可信邊界：** 在什麼資料、什麼條件、什麼誤差下，這個步頻值可以被報告；不是臨床邊界。

### 參考文獻

完整書目與 DOI 以 `docs/proposal-2026-11-18/references.md` 為基礎更新；新增文獻必須查證，不可幻覺。

- **TOAGA：** Mehdizadeh et al. 2022, *Scientific Data* 9:398.
- **Health&Gait：** Zafra-Palma et al. 2025, *Scientific Data* 12:44.
- **Pose models：** Cao et al. 2021（OpenPose）；Fang et al. 2023（AlphaPose）；Wu et al. 2019（Detectron2）.
- **Video gait validity：** Stenum et al. 2021；Michelini et al. 2020；Needham et al. 2021；Wade et al. 2022.
- **Gait events：** Zeni et al. 2008；Ghoussayni et al. 2004.
- **Calibration／selective prediction：** Guo et al. 2017；Geifman & El-Yaniv 2017；Angelopoulos & Bates 2021.
- **Conformal prediction：** Vovk, Gammerman & Shafer 2005；Barber, Candès, Ramdas & Tibshirani 2021（jackknife+）.
- **Binomial interval：** Clopper & Pearson 1934.
- **Bootstrap：** Efron & Tibshirani 1993.
- **Ensemble selection／GA：** Caruana et al. 2004；Holland 1975.
- **External validation／robustness：** Steyerberg & Vergouwe 2014；Hendrycks & Dietterich 2019.
- **Clinical context：** Studenski et al. 2011.

### 最後原則

- **負結果是結果，不是失敗。** 如果 80% 區間太寬，那是資料量的答案，不是把門檻放寬的理由。
- **不要用「模型排名」代替「區間」。** Detectron 是主要估計器，不是冠軍。
- **不要用「平均」代替「個體」。** 11 位受試者的逐人結果、worst case 與 CI 要跟平均一起看。
- **不要用「97 段」代替「88 段」。** 靈敏度不是主要結果；clip 集合不同，不能直接比較。
- **不要用「90%」代替「80%」。** 次要輸出通過，不代表主要輸出通過。
- **不要用「權重探索」代替「主要校準」。** 權重是次要探索，沒有改善就說沒有。
- **不要用「calibration」代替「clinical validation」。** 統計區間不是臨床保證。
- **不要讓簡報比資料更自信。** 每個數字都要有來源、每個 claim 都要有邊界。
- **不要用「真實影像」換取說服力。** 隱私紅線不能交易。
- **語言一致：** 給人看的用台灣繁體中文，給機器看的用英文。

---

## 完成定義

- [x] 本 spec 經使用者確認，tickets 已拆分並核准。
- [x] Canonical calibration artefact 可在 clean checkout 重跑；manifest 完整、`git_dirty=false`。
- [x] 88 段主要分析與 97 段靈敏度都完成；80%／90% 的命中人數、平均寬度、Clopper–Pearson 區間、逐人結果、評估區間、部署區間、判定都齊全。
- [x] 風險條件式校準完成或明確標 `not_estimable`；結果放備份與問答。
- [x] 權重探索 artefact 完成：5% 格子、1% 參考、基因演算法、預算對齊、嵌套留一、grid vs GA 比較、加權估計校準；`claim_role=exploratory_secondary`。
- [x] 25 頁期末報告由 `ReportData`／`deck_numbers.json` 生成；11 個段落齊全；無硬編碼數字、無 placeholder、無溢出。
- [x] 每個內容頁有視覺；`visual_assets.json` 完整；每張圖有圖說、來源、alt text；無真實參與者影像。
- [x] PDF 與 PPTX 頁數一致（25 頁）；兩者的數字與 canonical artefacts 一致。
- [ ] 10 分鐘講稿完成；工具估算 570 秒；人工實測 570–600 秒；Q&A 至少 12 題；邊界句齊全。
- [x] 每頁有 takeaway 與來源；成果區段的數字有 speaker notes 來源。
- [x] 文件同步：README、spec、tickets、references、CONTEXT（若需要）；語言政策更新；`AGENTS.md` 重建。
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 全綠。
- [x] `node scripts/check-tracked-secrets.cjs` 通過；staging 沒有 participant data、影片、frames、pose dumps。
- [x] 最終 code review（standards＋spec 兩軸）完成；findings 已修復。
- [x] PR title／description 與 branch 的原始需求、變更內容、wide／negative results 一致；與 main 無衝突。
- [x] 公開簡報只有兩份：先導提案保留、期末報告直接覆蓋；2026-12-02 舊期末報告未合併。

> 封存註記（2026-12-10）：上列項目除「人工實測 570–600 秒」外皆已完成並經雙軸 review；人工實測仍為 `pending_human`，講稿維持 `draft`，列為簡報前的人工作業，不阻擋合併。
