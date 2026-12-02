# Spec — 提案重寫與三週驗證計畫

**Feature slug:** proposal-rewrite  
Status: archived (2026-12-02)  
**Date:** 2026-11-17  
**Owner:** R1（AI／CV）＋ R2（臨床評估與研究作業）  
**Public deliverable:** 23 頁技術規格書（PPTX＋PDF）與同步文件  
**Internal deliverable:** 本 spec；作為實作、測試與驗收的共同依據

---

## Problem Statement

目前的提案包是「8 分鐘、20 頁的推銷簡報」，不是可供審查的技術規格書。委員無法在現有文件裡判斷方法是否成立、結果是否可信、限制是否被如實揭露。這個問題不是調整文案即可解決，而是文件結構、證據鏈、方法實作與可重現性同時不足。

### 委員意見的五個類別

1. **外部效度不足**：所有證據只來自 TOAGA。沒有第二個資料集，無法回答「換相機、換場域、換年齡層會不會失效」。
2. **共同失效未處理**：三個姿態模型可能一起錯。現有的 confidence 與跨模型共識都無法偵測「三個模型同時失效」，提案卻仍輸出一個看似確定的 cadence。
3. **方法沒有落地**：P2（可靠度加權融合）沒有實作、沒有 LOSO 結果、沒有 coverage 曲線。比較表裡沒有「我們的方法」的真實數字，只有 pilot 的描述性統計與 oracle 上限。
4. **時程與範圍不可信**：原本 12 週、兩個人，同時承諾外部驗證、光流補位、完整實驗與論文。沒有說清楚哪些不做，也沒有 go/no-go gate。
5. **表達與可重現性不足**：公式沒有符號定義；前處理只寫「帶通濾波」卻沒有頻率、階數、相位與影響；沒有架構圖、變數關係圖與對比表；簡報數字是硬編碼，pilot 程式不在 `src/`，無法從 commit 重跑。

### 文件內部的矛盾

除了委員意見，現有文件彼此也不一致：

- 共識書的 H1 門檻是 MAE ≤ 3.0、非劣性 ≤ 1.5；新的實驗設計是 G1 ≤ 1.20、G2 ≤ 1.00。
- 共識書把 P3 光流寫成 H2 的主要實驗；新的三週範圍只保留原理與 protocol，不進結果表。
- 共識書的模組 A／B／C／D 與新的 P2 四特徵模型不是同一套方法。
- 共識書原本寫 12 週，已改為三週版；共識書、簡報與講稿現在一致。
- README 原本仍寫 20 頁、8 分鐘、未 commit；簡報產生器原本仍是舊版 20 頁。

這些矛盾會讓審查者無法判斷哪一份文件才是有效承諾。重寫必須把它們收斂成一個版本、一組數字、一套限制。

---

## Solution

把整個提案包重寫為一份**技術規格書**，並用三週完成方法實作、內部實驗、外部 transport pilot、壓力測試與文件同步。

公開交付物是 23 頁的技術規格書簡報，依標準學術結構排列：

1. 問題背景與數據觀察。
2. 方法論架構圖（五階段）。
3. 實驗設定與資料描述。
4. 技術解釋（前處理、事件與 cadence、光流、可靠度、融合）。
5. 對比表（MAE、Pearson r、worst-case、80% coverage）。
6. 外部驗證與壓力測試。
7. 限制、風險、三週時程與結論。

方法主體是 **P2：可靠度加權融合＋abstain**。用四個可觀測特徵預測每個 clip／模型的誤差，據此給權重，以 weighted median 融合；當有效樣本數不足或共同失效旗標成立時退出。P3 光流只寫定義、原理與啟用 protocol，不在三週內實作，也不進結果表。

證據分三層：

- **內部實驗**：TOAGA、LOSO、11 位 Xsens 可用受試者、subject-level cadence。
- **外部 transport pilot**：Health&Gait、40 位 × 2 段（usual／fast）= 80 clips、三個模型、中央 80% 窗口。
- **壓力測試**：時間窗位移、前處理敏感度、合成擾動。

所有最終數字必須由 `src/gait_analysis/` 的 typed pipeline 產生，並記錄在 run manifest。pilot 程式只保留為 exploratory 對照，不再作為簡報數字的來源。

如實呈現邊界：Detectron 在 TOAGA 的 MAE 是 0.93，Median3 是 1.41，oracle 是 0.89；P2 不保證在 100% coverage 打敗 Detectron。P2 的價值是「在不知道哪個模型最好的情況下仍接近最佳」，以及「在共同失效時能 abstain」。若結果不如預期，照 negative result 規則報告，不調參重跑、不挑有利指標。

---

## User Stories

### 審查與閱讀

1. 作為一位審查委員，我希望第一眼就看出這是一份技術規格書而不是推銷稿，以便在短時間內判斷方法是否可審查。
2. 作為一位審查委員，我希望每一頁都先給數據或事實、再給分析推論、最後給初步結論，以便檢查邏輯是否有跳躍。
3. 作為一位審查委員，我希望每個公式旁邊都有符號定義表，以便我不需要猜測 \(w_i\)、\(\hat{\sigma}_i^2\)、\(\epsilon\) 的意義。
4. 作為一位審查委員，我希望看到前處理的輸入、數學變換、參數、原因與對後續數據的影響，以便判斷結果是否由前處理造成。
5. 作為一位審查委員，我希望看到流程架構圖、變數關係圖與對比表格，以便理解五個階段如何串聯、方法與 baseline 的差異在哪裡。
6. 作為一位審查委員，我希望看到 Detectron 0.93、Median3 1.41、oracle 0.89 與 P2 的真實結果並列，以便判斷 P2 是否值得。
7. 作為一位審查委員，我希望看到 worst-case 與 80% coverage 的結果，以便判斷方法在高風險個案與選擇性預測下的表現。
8. 作為一位審查委員，我希望看到外部驗證的設計、樣本、窗口與終點，以便判斷跨資料集可攜性。
9. 作為一位審查委員，我希望看到限制與 negative result 的處理規則，以便判斷團隊是否誠實。
10. 作為一位指導老師，我希望看到三週工作包、每週產出與 gates，以便判斷時程是否可行。
11. 作為一位指導老師，我希望看到下載、推論或搬遷失敗時的 fallback，以便在延誤時做決策。
12. 作為一位臨床合作者，我希望看到 cadence 的定義、單位與參考標準，以便理解數字的臨床意義。
13. 作為一位臨床合作者，我希望看到 abstain 與 quality flag 的意義，以便知道何時不應該使用結果。
14. 作為一位臨床合作者，我希望看到「不是診斷、不是跌倒預測、不是治療建議」的邊界，以便避免過度解讀。

### 方法與實驗

15. 作為 R1，我希望用一個指令重跑 TOAGA 實驗，以便在改動後更新所有數字。
16. 作為 R1，我希望用 typed config 控制濾波、峰值、ACF、ridge、ESS 與 coverage 參數，以便做敏感度分析。
17. 作為 R1，我希望用 LOSO 與凍結的 split 避免受試者洩漏，以便結果可辯護。
18. 作為 R1，我希望用四個特徵的 ridge 模型，以便在 11 位受試者的小樣本下避免過擬合。
19. 作為 R1，我希望用 weighted median 與 ESS，以便融合穩健且能在證據不足時退出。
20. 作為 R1，我希望用規則式 common-mode 旗標，以便在三個模型共同失效時 abstain。
21. 作為 R1，我希望所有方法在 80% coverage 使用同一批 retained clips，以便分離「融合效果」與「挑選效果」。
22. 作為 R1，我希望用 subject-clustered bootstrap 與 paired tests，以便報告不確定性而不是只報點估計。
23. 作為 R1，我希望用 Health&Gait 做 external transport pilot，以便回答「換資料集會不會全廢」。
24. 作為 R1，我希望用中央 80% 窗口與全段／中央 60% 敏感度，以便處理 OptoGait bbox 未公開的限制。
25. 作為 R1，我希望用時間窗位移、前處理敏感度與合成擾動做壓力測試，以便知道方法的邊界。
26. 作為 R1，我希望用 manifest 記錄 commit、config、模型版本與輸入雜湊，以便任何數字都能重現。
27. 作為 R1，我希望 P2 的 100% coverage 與 80% coverage 分開評估，以便避免用 abstain 美化主要結果。

### 文件與協作

28. 作為 R2，我希望 QA 預答已更新到新的 gates、外部驗證與三週時程，以便回答委員問題。
29. 作為 R2，我希望共識書、簡報、README 與 QA 的數字完全一致，以便排練時不矛盾。
30. 作為 R2，我希望三週分工與審查點寫清楚，以便安排會議與人工確認。
31. 作為 R2，我希望簡報的每一頁都有一個明確的訊息，以便在有限時間內掌握敘事。
32. 作為團隊成員，我希望有一個中性的文件標題與版本，以便所有文件使用同一個身分。
33. 作為團隊成員，我希望有一個 banned phrase 檢查，以便語氣不會回到浮誇與反問。
34. 作為團隊成員，我希望有一個逐頁檢查清單，以便 23 頁沒有溢出、重疊或缺圖。
35. 作為團隊成員，我希望 negative result 有預先約定的寫法，以便結果不如預期時不造假。
36. 作為團隊成員，我希望三週結束時有明確的完成定義，以便知道何時停止調整。

### 重現與治理

37. 作為一位重現者，我希望 README 提供從乾淨環境到重建簡報的完整指令，以便我不需要猜測。
38. 作為一位重現者，我希望看到 `.tex` 與 `.drawio` 原始檔，以便修改公式與圖表而不是重畫。
39. 作為一位重現者，我希望看到 synthetic fixture 與測試，以便驗證事件偵測與 cadence 的計算。
40. 作為一位重現者，我希望看到資料授權與不下載規則，以便合法使用 TOAGA 與 Health&Gait。
41. 作為一位維護者，我希望 stage boundaries 是 typed models，以便擴充時不會破壞其他階段。
42. 作為一位維護者，我希望失敗時回傳帶 stage 名稱的 typed error，以便定位問題。
43. 作為一位維護者，我希望 quality flags 是 machine-readable，以便報表與 UI 不會隱藏低品質結果。
44. 作為一位資料治理人員，我希望 repo 沒有影片、frames、pose dumps 或個資，以便合規。
45. 作為一位資料治理人員，我希望只使用公開資料集與聚合數字，以便審查與分享。
46. 作為一位資料治理人員，我希望 raw data 保持唯讀，以便任何衍生檔案都能重新產生。
47. 作為一位未來讀者，我希望看到 out-of-scope 清單，以便知道這份研究沒有宣稱什麼。
48. 作為一位未來讀者，我希望看到 negative result 與 boundary condition，以便不會把方法用在未驗證的場域。

---

## Implementation Decisions

### D1. 文件定位、標題與版本

- 公開文件定位為「技術規格書」，不是「提案腳本」或「推銷簡報」。
- 標題改為中性版本：**「可靠度感知融合於高齡者影像步態分析：方法、驗證與限制」**。英文：**Reliability-Aware Fusion for Vision-Based Gait Analysis in Older Adults: Method, Validation, and Limitations**。
- 舊標題「信心度不可信……」不再使用，因為它把一個需要證明的命題放在標題上，且帶有評價語氣。
- 版本統一為 **v2.0**，日期 **2026-11-18**；文件狀態寫明「提案技術規格書；三週實驗結果於計畫結束後定版」。
- 所有文件使用同一個標題、版本、日期與團隊名稱。

### D2. 同步範圍

本次重寫包含：

1. 研究計畫共識書：改寫為 v2.0，更新問題、假設、方法、實驗、評估、三週時程、風險與限制。
2. QA 預答：更新至 v2.0，修訂 Q4（共識標籤的循環性）、Q5（共同失效）、Q9（小樣本與非獨立 clip），新增外部驗證、Health&Gait 窗口、P2 與 Detectron 的關係、三週可行性、negative result 等問答。
3. README：更新檔案地圖、23 頁結構、build 指令、關鍵數字、已知邊界與 commit 狀態。
4. pilot README：標明 pilot 是 exploratory，最終數字改由 `src/` 產生；保留已知偏差清單。
5. MANIFEST：更新 build script、PPTX、PDF、圖表、`.tex`、`.drawio` 的雜湊與重建指令。
6. 簡報產生器：重寫為 23 頁。
7. 圖表與公式：新增 `.drawio`、`.tex` 原始檔與對應 PNG。

不在本次同步範圍：

- `講稿_8分鐘.md` 與 `兩天執行清單.md` 保留為歷史參考，不重寫；README 標記為 superseded。若未來需要口頭報告，另寫一份符合新結構的短講稿。
- 不新增臨床試驗文件、IRB 文件或參與者同意書。

### D3. 23 頁結構

| # | 章節 | 內容 | 視覺 |
|---:|---|---|---|
| 1 | 標題 | 中性標題、版本、日期、範圍 | 無 |
| 2 | 問題背景 | 影片步態的可近性與量測限制；誤差來源 | 流程圖 |
| 3 | 數據觀察 | 同一批人、三個模型的 cadence 差異（11.9／89.2／28.6） | 點圖＋差值表 |
| 4 | 數據觀察 | OpenPose confidence 與跨模型偏離無關（ρ = .07, p = .45, n = 116） | 散點圖 |
| 5 | 研究問題 | H1、H1b-1、H1b-2、H2 的定義與終點 | 假設表 |
| 6 | 文獻 | 姿態模型、臨床步態、可靠度融合三條線 | 對比表 |
| 7 | 研究缺口 | 外部可攜性、共同失效、abstain | 缺口矩陣 |
| 8 | 方法總覽 | 五階段：前處理 → 多模型 → 事件 → 可靠度 → 融合 | 架構圖 |
| 9 | 資料 | TOAGA 與 Health&Gait 的來源、規模、真值、授權 | 資料表 |
| 10 | 前處理 | Input → Algorithm → Output；0.5–4 Hz、filtfilt、峰值規則 | 流程圖＋參數表 |
| 11 | 事件與 cadence | stride、cadence 公式與符號表 | 公式＋時序圖 |
| 12 | 光流 | 定義（像素位移向量場）→ 原理 → 何時啟用 | 原理圖 |
| 13 | 可靠度模型 | 四個特徵 → 預測誤差 → \(\hat{\sigma}\) | 特徵關係圖＋表 |
| 14 | 融合 | \(w_m \propto 1/(\hat{\sigma}_m^2+\epsilon)\)、weighted median、ESS abstain | 變數關係圖＋符號表 |
| 15 | 實驗設定 | LOSO、80% coverage、窗口、指標 | 設計表 |
| 16 | 對比方法 | 單一模型、Mean3、Median3、confidence-weighted、P2、oracle | 對比表 |
| 17 | 主要結果 | subject-level MAE、Pearson r、worst-case、80% coverage | 結果表 |
| 18 | 選擇性預測 | coverage–error 曲線、false-confidence rate、校準 | 曲線圖＋校準圖 |
| 19 | 外部驗證 | Health&Gait 80 clips、中央 80% 窗口、三個模型 | 流程圖 |
| 20 | 壓力測試 | 時間窗位移、前處理敏感度、合成擾動 | 矩陣表 |
| 21 | 限制 | 樣本、同步、窗口、場域、共同失效、臨床邊界 | 風險表 |
| 22 | 時程 | 三週工作包與 gates | 甘特圖 |
| 23 | 結論 | 可支撐與不可支撐的宣稱、negative result、可重現性 | 短段落＋要點 |

頁面規則：

- 第 2–22 頁每頁只有一個主要論點；標題是中性名詞片語，不是問句或口號。
- 第 3、4、17、18 頁的數據圖必須附上資料表或文字摘要，不能只有圖。
- 第 8、10、12、13、14、19、22 頁的圖必須是向量概念圖（Draw.io 或原生形狀），不是文字堆疊。
- 第 23 頁不用條列式堆砌；用 3–4 段短段落說明「已支撐」、「未支撐」、「如何重現」。

### D4. 語氣與寫作規則

強制規則：

- 使用客觀、中性、敘述式學術用語；主詞用「本研究」或「本方法」，不用「我們」感嘆或自我評價。
- 每一頁遵循「數據觀察 → 分析推論 → 初步結論」；技術頁遵循「定義 → 原理 → 應用」。
- 每個數字都要有單位、層級（clip／subject）、參考標準與來源。
- 每個圖都要有 caption、來源註記與一句文字摘要。
- 每個公式都要有符號表；每個符號都要有定義、單位／範圍。

禁止清單：

- 禁止反問句、驚嘆號、命令句與短影音式標題。
- 禁止「警訊」、「核心技術」、「共同空白」、「問題是真的」、「破解」、「痛點」、「漂亮」、「厲害」、「驚人」等浮誇或口語詞。
- 禁止比喻（例如「像老師改考卷」）；直接用技術術語。
- 禁止只用條列式文字堆砌一頁；至少要有表格、圖或公式其中之一。
- 禁止把 correlation 當成 accuracy、把 pilot 描述性統計當成 out-of-sample 效能、把 oracle 當成可部署方法。
- 「confidence 與跨模型偏離無關」不能寫成「confidence 與真值誤差無關」；前者是 pilot 實測，後者需要以 Xsens 誤差直接檢定。變數名稱必須寫清楚。
- 禁止在結果未產生前填入推測數字；未完成就寫「pending」並在最終版移除。

### D5. 公式與符號表

公式以 LaTeX 撰寫，`pdflatex` 編譯為 PDF，`pdftoppm` 輸出 600 dpi PNG；背景色固定為 `#F6F4EF`，避免白框。`.tex` 原始檔與 PNG 都進 git；build 只讀 PNG。

每個公式頁必須有符號表。至少包含：

1. **Cadence**
   \[
   c = \frac{120}{T_{\mathrm{stride}}}
   \]
   其中 \(c\) 是 cadence（steps/min），\(T_{\mathrm{stride}}\) 是同一側連續兩個事件的時間差中位數（s）。

2. **ACF 週期性**
   \[
   R(\tau)=\frac{\sum_t (y_t-\bar{y})(y_{t+\tau}-\bar{y})}{\sum_t (y_t-\bar{y})^2}
   \]
   其中 \(y_t\) 是濾波後的踝關節垂直座標，\(\tau\) 是 lag（s），\(R(\tau)\) 在 0.4–2.0 s 間的最大值作為週期性分數。

3. **可靠度目標**
   \[
   \hat{y}_{i,m}=\log\left(\left|c_{i,m}-c^{\mathrm{ref}}_{s(i)}\right|+1\right)
   \]
   其中 \(i\) 是 clip，\(m\) 是模型，\(s(i)\) 是該 clip 的受試者，\(c^{\mathrm{ref}}\) 是 Xsens 參考 cadence。

4. **預測不確定性**
   \[
   \hat{\sigma}_{i,m}=\exp(\hat{y}_{i,m})-1
   \]
   \(\hat{\sigma}_{i,m}\) 是模型 \(m\) 在 clip \(i\) 的估計誤差（steps/min），下限為 0。

5. **融合權重**
   \[
   w_{i,m}\propto\frac{1}{\hat{\sigma}_{i,m}^{2}+\epsilon}
   \]
   符號表必須列出：
   - \(w_{i,m}\)：模型 \(m\) 在 clip \(i\) 的加權係數，無單位，所有模型權重正規化為和 1。
   - \(\hat{\sigma}_{i,m}^{2}\)：模型 \(m\) 在 clip \(i\) 的估計變異數（steps/min 的平方）。
   - \(\epsilon\)：防止分母為零的平滑參數，固定為 1.0（steps/min 的平方）。

6. **Weighted median**
   將 cadence 依大小排序，累積權重第一次達到 0.5 的值即為 weighted median。

7. **有效樣本數**
   \[
   \mathrm{ESS}=\frac{\left(\sum_m w_{i,m}\right)^2}{\sum_m w_{i,m}^{2}}
   \]
   ESS 是參與融合的有效模型數；ESS < 2.0 時 abstain。

8. **評估指標**
   \[
   \mathrm{MAE}=\frac{1}{n}\sum_{s=1}^{n}\left|\hat{c}_s-c^{\mathrm{ref}}_s\right|,\qquad
   r=\frac{\sum_s(\hat{c}_s-\bar{\hat{c}})(c^{\mathrm{ref}}_s-\bar{c}^{\mathrm{ref}})}
   {\sqrt{\sum_s(\hat{c}_s-\bar{\hat{c}})^2}\sqrt{\sum_s(c^{\mathrm{ref}}_s-\bar{c}^{\mathrm{ref}})^2}}
   \]
   \(\hat{c}_s\) 是受試者 \(s\) 的估計 cadence，\(c^{\mathrm{ref}}_s\) 是 Xsens 參考 cadence，\(n=11\)。

符號表格式固定為三欄：符號、定義、單位／範圍。公式圖片下方必須留白，不與符號表重疊。

索引慣例：本 spec 用 \(i\) 代表 clip、\(m\) 代表模型。簡報第 14 頁可省略 clip 索引，寫成 \(w_m \propto 1/(\hat{\sigma}_m^2+\epsilon)\)；符號表必須說明 \(m\) 是模型索引、當前 clip 的 \(i\) 省略。同一頁不得用 \(i\) 同時代表 clip 與模型。

各頁公式與必要符號表：

| 頁 | 公式 | 符號表必須包含 |
|---:|---|---|
| 11 | \(c=120/T_{\mathrm{stride}}\) | \(c\)、\(T_{\mathrm{stride}}\)，以及 cadence 的單位 steps/min |
| 12 | 亮度恆常 \(I_xu_x+I_yu_y+I_t=0\) | \(I\)、\(I_x\)、\(I_y\)、\(I_t\)、\(u_x\)、\(u_y\) |
| 13 | \(\hat{y}=\log(\lvert c-c^{\mathrm{ref}}\rvert+1)\)、\(\hat{\sigma}=\exp(\hat{y})-1\) | \(\hat{y}\)、\(c\)、\(c^{\mathrm{ref}}\)、\(s(i)\)、\(\hat{\sigma}\) |
| 14 | \(w_m\propto 1/(\hat{\sigma}_m^2+\epsilon)\)、ESS | \(w_m\)、\(\hat{\sigma}_m^2\)、\(\epsilon\)、\(\mathrm{ESS}\)、\(m\) |
| 17–18 | MAE、Pearson r、coverage、false-confidence rate | \(\hat{c}_s\)、\(c^{\mathrm{ref}}_s\)、\(n\)、retained／total clips、分子／分母 |

若某一頁只顯示公式而沒有表格，該頁視為未完成，不得進入最終 build。

### D6. 圖表產生流程

- **概念圖與流程圖**：Draw.io 繪製，輸出 PNG；`.drawio` 原始檔進 git。
  - 五階段架構圖（第 8 頁）。
  - 前處理 Input → Algorithm → Output（第 10 頁）。
  - 光流原理圖（第 12 頁）。
  - 可靠度特徵關係圖（第 13 頁）。
  - 融合變數關係圖（第 14 頁）。
  - 外部驗證流程圖（第 19 頁）。
  - 三週甘特圖（第 22 頁）。
- **資料圖**：matplotlib 產生 PNG，包含點圖、散點圖、coverage–error 曲線、校準圖、壓力測試長條圖。座標軸必須有單位，數字使用 tabular 對齊。
- **對比表**：python-pptx 原生表格，不用圖片，確保可編輯與可讀。
- **風格**：使用既有 PAPER／INK／TEAL／ORANGE／GOLD／MUTED／RULE 色票；同一種意義只用一種顏色；quality flag 的顏色不能重用於 left/right 或 model series。每張圖都要有文字摘要，不能只靠顏色。
- **建置順序**：先產生 `.tex` 與 `.drawio` PNG，再跑簡報產生器；簡報 build 不依賴 Draw.io 或 LaTeX。Draw.io AppImage 放本機快取，不進 git。
- **Node 協調腳本**：用 Node 腳本呼叫 `pdflatex`、`pdftoppm` 與 Draw.io CLI，提供一個指令重產所有資產；Node 不是簡報 runtime 依賴。

### D7. 前處理透明化

前處理頁與共識書必須用同一個表格，列出輸入、數學變換、參數、原因與對後續數據的影響。

| 步驟 | 輸入 | 數學變換 | 參數 | 原因 | 對後續數據的影響 |
|---|---|---|---|---|---|
| 時間軸 | 原始 pose CSV 的 time 欄 | 線性插值到均勻 30 Hz 網格 | 30 Hz | pose 時戳不是等間距；事件偵測需要均勻取樣 | 保留原始 dt 的中位數、IQR、掉幀率；不假設等間距 |
| 缺值 | 左／右踝 y(t) | 先重取樣到 30 Hz 網格，再對網格上的缺值做線性內插，只用於事件偵測 | 缺口前後各一個網格點；邊緣用最近值 | 峰值偵測不能處理 NaN；此順序與 pilot 一致，避免單一缺值在原始時間軸上被內插成窄尖峰 | confidence 不內插；缺值率與低信心比例以來源影格為分母（`*_source_frac`）；邊緣填補比例以 30 Hz 網格樣本為分母（`*_grid_frac`） |
| 帶通 | 內插後的 y(t) | 2 階 Butterworth band-pass，`filtfilt` 零相位 | 0.5–4 Hz | 移除低於 0.5 Hz 的透視漂移與高於 4 Hz 的抖動，保留步態週期與諧波 | 零相位避免事件時間延遲；stride > 2.0 s（cadence < 60 steps/min）已低於 0.5 Hz 通帶，振幅會被衰減 |
| 峰值 | 濾波後的 y(t) | 局部最大值 | peak_min_separation_s = 0.5 s（30 Hz 網格下 15 frames）；prominence = 0.30 × SD | 避免同一步被重複計數；抑制小抖動 | 分離時間以秒記錄，再由目標取樣率換算成 frames；shuffling 或低振幅步態可能少算，需看事件數 |
| 事件篩選 | 峰值時間 | 每側 ≥3 個峰值；pooled stride intervals ≥4；stride 0.5–2.5 s | 每側 3；pooled 4；0.5–2.5 s | 排除非步行或追蹤失敗的片段；絕對事件數隨 clip 長度變動（3.8–20.8 s），不適合作為固定門檻 | 不符合者標記 `invalid_events`，不進入 cadence；`n_events` 仍逐 clip 記錄 |
| 週期性 | 濾波後的 y(t) | 左右兩側 ACF 在 0.4–2.0 s 的最大值，取較小值 | 門檻 0.20 | 確認訊號有步態週期 | 任一個低於門檻標記 `no_periodicity`，該 clip 不採用；任一 plausible stride interval 超過 2.0 s 時 ACF 視窗與高通都無法完整支持，該 clip 仍保留但標記 `stride_outside_periodicity_support` |
| 聚合 | 每側 stride 區間 | 取中位數 | 每 clip 一個值 | 降低單一錯誤事件的影響 | cadence = 120 / median stride；受試者層級再取 clip 中位數 |
| 移動平均 | 原始 y(t) | 5 點移動平均 | 只用於敏感度與 B0 | 重現舊管線的平滑作法 | 不進主要結果；若使用，必須與主結果並列 |

補充規則：

- `smooth5` 不在主要路徑；只在 B0 與敏感度分析中使用。
- B0 是文件化的舊管線 reimplementation：5 點移動平均 → 4 Hz 低通 → detrend → 局部最大值。不是原稿逐行執行，必須如實標註。
- 敏感度至少包含：0.4–4／0.5–4／0.6–4 Hz；分離時間 0.4／0.5／0.6 s（30 Hz 下 12／15／18 frames）；prominence 0.2／0.3／0.4 SD；重採樣與原始時戳。
- 每個 clip 的 `dt_median`、`dt_iqr`、`missing_frac`、`event_count`、`acf_peak`、`stride_median` 都要寫進 sequence features，供可靠度模型與品質旗標使用。

### D8. P2 方法定義

P2 是 clip 層級的可靠度加權融合，包含三個部分：誤差預測、加權融合、abstain。

**分析單位**：clip \(i\)、模型 \(m\)。TOAGA 的 11 位 Xsens 可用受試者共有 287 個 clip–model 觀測；subject-level 評估單位是 11 位受試者。

**特徵（固定四個）**：

| 特徵 | 定義 | 預期方向 | 來源 |
|---|---|---|---|
| 跨模型偏差 | \(\left\lvert c_{i,m}-\operatorname{median}_{k\ne m}c_{i,k}\right\rvert\) | 越高越不可靠 | 三個模型的 cadence |
| 踝關節 confidence | clip 內踝關節 confidence 的平均 | 越低越不可靠 | pose CSV |
| 缺值率 | 踝關節 y(t) 缺失或 confidence < 0.30 的幀比例 | 越高越不可靠 | pose CSV |
| ACF 週期性 | 0.4–2.0 s 間 ACF 最大值 | 越低越不可靠 | 濾波後的 y(t) |

Confidence 政策：released tracker 分數沒有跨模型標定，數值不能當成機率，也不能直接比較。TOAGA 的踝關節欄位最大值為 1.032，非踝欄位可達 5.474，因此 ingest 不預設 `[0, 1]` 範圍檢查；`low_confidence_threshold = 0.30` 是 pilot 的操作門檻，只用來產生 quality 特徵，不用來丟棄影格。三個模型的低信心比例差異很大（AlphaPose 0.065%、Detectron 67.7%、OpenPose 0.33%），所以 confidence 特徵只在同一模型內有方向意義，跨模型比較必須看相對排名或另外做校正。

**模型**：

- Ridge 線性迴歸，固定 `alpha = 1.0`；不做 inner-loop 調參，避免在 11 位受試者上過擬合。
- 特徵標準化只用訓練折的 mean／SD；測試折不參與。
- 目標是 \(\log(|c_{i,m}-c^{\mathrm{ref}}_{s(i)}|+1)\)；LOSO 11 折，測試受試者的所有 clip 都不在訓練折。
- 預測 \(\hat{\sigma}_{i,m}=\exp(\hat{y}_{i,m})-1\)，下限截斷為 0。
- 主要模型不加入 model ID one-hot；model ID 只在敏感度分析中使用，避免把「模型別的平均偏差」誤當成可靠度訊號。
- mixed-effects 模型只當 sensitivity analysis，不當主要模型；若收斂不穩，如實報告。

**缺失特徵處理**：

- 跨模型偏差需要至少兩個模型；若某 clip 只有一個模型，該特徵以訓練折中位數填入，並標記 `single_model`。
- 踝關節 confidence 缺失時，以訓練折中位數填入，標記 `confidence_unavailable`。特徵要求兩側踝關節都有 confidence；只有單側可用時不以單側平均替代，直接視為缺失並標記，避免單側平均與雙側平均混用。
- ACF 無法計算時，以訓練折中位數填入，標記 `acf_unavailable`。
- 缺值率永遠可計算（0 到 1），不需要插補。
- 所有插補參數只從訓練折估計；測試折與外部資料使用凍結值。
- 只有一個模型的 clip 在 80% coverage 會因 ESS < 2 而 abstain；在 100% coverage 仍輸出該模型的 cadence，但必須帶 `single_model` 旗標。報告 `single_model` 與各缺失特徵的比例。

**融合**：

- \(w_{i,m}\propto 1/(\hat{\sigma}_{i,m}^{2}+\epsilon)\)，\(\epsilon=1.0\)。
- 用 weighted median 融合 cadence，不用 weighted mean；weighted mean 列為 sensitivity。
- 100% coverage 時，每個 clip 都強制輸出 cadence；ESS 與 common-mode 旗標照常記錄，但不排除 clip。這是 G1 的評估方式，避免用 abstain 美化主要結果。
- 80% coverage 時，依 gate 的可靠度排序保留 80% clips；ESS < 2.0 或 `common_mode_risk` 的 clip 不進入 retained set。所有方法共用同一批 retained clips。
- 若某位受試者保留的 clip 少於 50%，標記並從 80% coverage 的主要統計中排除；同時報告被排除的受試者數。若超過 20% 受試者被排除，80% coverage 結果標記為不穩定，改以 coverage–error 曲線為主要呈現。
- 最終外部驗證模型用全部 11 位 Xsens 受試者訓練，凍結係數與標準化參數；Health&Gait 的標籤不參與訓練。

**Baselines**：

| 代號 | 方法 | 定義 | 角色 |
|---|---|---|---|
| B1 | AlphaPose | 單一模型 cadence | 過去作法 |
| B2 | OpenPose | 單一模型 cadence | 過去作法 |
| B3 | Detectron | 單一模型 cadence | TOAGA 上的強 baseline（MAE 0.93） |
| B4 | Mean3 | 三個模型算術平均 | 融合 baseline |
| B5 | Median3 | 三個模型中位數 | 強融合 baseline（MAE 1.41） |
| B6 | Confidence-weighted | 以原始踝關節 confidence 為權重的 weighted mean | 「把 confidence 當權重」的過去作法 |
| P2 | Ours | 四特徵 ridge＋weighted median＋ESS／common-mode abstain | 本方法 |
| Oracle | 上限 | 每個 clip 選絕對誤差最小的模型 | 只當上限，不可部署 |

Confidence-weighted 使用原始 confidence，不先做 isotonic 校正；這是因為提案要檢驗「原始 confidence 是否可直接當權重」。若時間允許，另做 isotonic-calibrated confidence-weighted 作為 sensitivity，但不列入主要比較表。

### D8b. 光流（P3）的定位與 protocol

P3 不在三週內實作，也不進結果表；但簡報第 12 頁必須把定義、原理與應用講清楚，避免只寫「用光流補位」而沒有解釋。

**定義**：光流（optical flow）是連續兩幀之間，影像平面上像素表觀位移的二維向量場：
\[
\mathbf{u}(x,y)=\left(u_x(x,y),u_y(x,y)\right)
\]
其中 \(u_x\) 與 \(u_y\) 是像素在 x／y 方向的位移速度（pixel/frame）。它是「表觀運動」，不是物件真實的 3D 速度。

**原理**：假設短時間內同一物體的亮度不變，
\[
I(x,y,t)=I(x+u_x\Delta t,\;y+u_y\Delta t,\;t+\Delta t)
\]
對上式做一階泰勒展開，得到亮度恆常方程式：
\[
I_xu_x+I_yu_y+I_t=0
\]
其中 \(I_x,I_y,I_t\) 是影像對 x、y、t 的偏導數。單一像素只有一個方程式、兩個未知數，因此需要局部平滑或額外約束；Farnebäck 用多項式展開近似鄰域運動，RAFT 用深度網路學習對應關係。兩者都只能在紋理足夠、亮度穩定、位移不大的區域給出可靠結果。

| 符號 | 定義 | 單位／範圍 |
|---|---|---|
| \(I(x,y,t)\) | 影像在位置 \((x,y)\)、時間 \(t\) 的亮度 | 灰階值 |
| \(I_x,I_y\) | 亮度對 x、y 的空間梯度 | 灰階／pixel |
| \(I_t\) | 亮度對時間的梯度 | 灰階／frame |
| \(u_x,u_y\) | 像素表觀位移速度 | pixel／frame |

簡報第 12 頁必須附上這個符號表；若版面不足，至少要以文字定義 \(I_x,I_y,I_t,u_x,u_y\)，不能只放公式。

**應用**：當 pose 關鍵點缺失、遮擋或低可靠度時，畫面本身仍有週期性的垂直運動。P3 的 protocol 是：

1. 以 pose 踝點為中心，取 1.5× 踝距的 ROI。
2. 計算 ROI 內的垂直光流能量 \(E_y(t)=\sum_{(x,y)\in ROI}\lvert u_y(x,y,t)\rvert\)。
3. 在 0.5–4 Hz 帶通後找峰值，得到候選事件時間。
4. 用 dynamic programming 與 pose 事件對齊，允許 ±0.15 s 位移。
5. 只輸出事件時間，不輸出絕對尺度、不輸出 cadence 的絕對值。

**啟用條件**：pose 缺幀或遮擋、校準後可靠度低於 0.4、或跨模型事件時間差 > 0.15 s。

**失效模式**：孔徑問題、均勻紋理、背景運動、光線劇烈變化、遠景小人物、遮罩與影子。失效時退回 P2，標記 `flow_failed`；不得用光流結果覆蓋高信心 pose 事件。

**三週邊界**：不實作、不調參、不報結果；只把上述 protocol 寫進共識書與簡報，並在限制頁說明尚未驗證。

### D9. 共同失效與 abstain

共同失效不能只靠三個模型的共識偵測，因為共識本身可能一起錯。使用四個不依賴模型共識的訊號：

| 訊號 | 定義 | 最差方向 | 計算層級 |
|---|---|---|---|
| 影像清晰度 | 人體 ROI 的 Laplacian variance，逐幀平均 | 越低越差 | clip |
| 遮蔽比例 | 踝／膝／髖關鍵點缺失或 confidence < 0.30 的幀比例 | 越高越差 | clip |
| 追蹤連續性 | 踝與髖軌跡的 frame-to-frame 加速度中位數（正規化後） | 越高越差 | clip |
| 骨骼長度一致性 | hip–knee–ankle 距離的變異係數 | 越高越差 | clip |

規則：

- 每個訊號在訓練折內標準化，四分位門檻只在訓練折估計；測試折與外部資料使用凍結門檻。
- `confidence < 0.30` 是未標定的操作門檻，只用來定義遮蔽比例；不同模型的信心分布不可直接比較，四分位排名才是跨模型可用的訊號。
- 清晰度與 ACF 週期性以最低四分位為差；遮蔽、jitter、bone-length CV 以最高四分位為差。
- 四個訊號中有兩個以上落在最差四分位，標記 `common_mode_risk`。
- 80% coverage 時，`common_mode_risk` 的 clip 一律 abstain；100% coverage 時仍輸出，但必須帶旗標。
- 用合成擾動驗證旗標：clean 與 corrupted 的旗標率必須有明顯差異；報告 clean／corrupted 的旗標率與 false-confidence rate。
- 這個規則不需要標籤，不會出現「用共識訓練、再用共識評估」的循環。

**訊號可得性**：pilot 只使用 released pose CSV，沒有下載 TOAGA 影片；Laplacian variance 需要影片。實作時先確認 TOAGA 影片是否可取得、下載成本是否可接受：

- 若可取得：對 11 位 Xsens 受試者的 clips 下載影片，計算完整四個訊號。
- 若不可取得或成本過高：TOAGA 使用三個 pose-derived 訊號（遮蔽比例、追蹤連續性、骨骼長度一致性）中 ≥2 個判定；標記 `sharpness_unavailable`。Health&Gait 有影片，使用完整四個訊號。
- 這個差異必須寫進 manifest、簡報限制頁與共識書；不得假裝兩個資料集使用完全相同的訊號，也不得把 3 訊號版本的結果說成 4 訊號版本。

**實作定義**：

- 追蹤連續性：髖與踝的 x／y 軌跡取非均勻時間間隔的第二差分（三點 \(t_0<t_1<t_2\)，\(h_1=t_1-t_0\)、\(h_2=t_2-t_1\)）：
  \[
  f''(t_1)\approx\frac{2\left[h_2f(t_0)-(h_1+h_2)f(t_1)+h_1f(t_2)\right]}{h_1h_2(h_1+h_2)}
  \]
  得到 pixel/s²；再除以該 clip 的 hip–ankle 距離中位數（pixel），單位為 body-length/s²。中位數取所有 joint-axis 值的絕對值。這個形式讓掉幀不會被誤讀成加速度尖峰。
- 骨骼長度一致性：左右腿各自計算 hip–knee–ankle 距離的變異係數（SD／mean），再取兩側平均；左右腿的真實長度差異不會被當成不一致。
- 訓練折內某個 pose-derived 訊號的 SD 為零時，該訊號視為 unavailable，記入 `common_mode_signal_unavailable` 與 `common_mode.available_signals`；清晰度另記 `sharpness_unavailable`。不得用零寬四分位把測試 clip 全部標成最差。
- 若某一訓練折可用的訊號少於 2 個，無法套用「≥2 個最差」規則，該折 fail closed 並回報 typed error；不得默默停用 gate 或把缺訊號當成正常。
- clip 層級訊號由同一 clip 的各模型取中位數，避免單一模型失敗就觸發共同失效旗標。

### D10. 內部實驗與評估

**假設與終點**：

| 假設 | 內容 | 對應 gate | 主要終點 |
|---|---|---|---|
| **H1** | P2 在 100% coverage 的 subject-level cadence 優於 Median3 | G1 | MAE ≤ 1.20 steps/min |
| **H1b-1** | 可靠度模型預測的 \(\hat{\sigma}\) 與實際絕對誤差有單調關聯 | G4 | Spearman ρ ≥ 0.30；0.60 為 exploratory |
| **H1b-2** | 在 80% coverage 下，P2 的融合與 abstain 仍維持低誤差與低 worst-case | G2、S2 | MAE ≤ 1.00；最差受試者 ≤ 3.0 |
| **H2** | 在 TOAGA 凍結的 P2 能 transport 到 Health&Gait，且不劣於 TOAGA 固定的最佳單一模型 | S3 | MAE 不劣於 Detectron；理想 ≥10% 更好 |

舊共識書的 H2（光流補位）不再是一個待檢定假設；P3 只保留定義、原理與 protocol。舊的 H3（臨床關聯）也不在三週終點內，pilot 的臨床相關只作為描述性背景。

**資料**：TOAGA，14 位受試者、394 個 pose 檔案、383 個可用 pose 檔案（model–clip rows）、11 位 Xsens 可用。Top／bottom 兩個機位視為獨立 view strata，不配對、不做跨視角同步。

**層級校正**：pilot 的 `n_usable = 383` 是「可用 pose 檔案數」，不是 unique clips。`subject_xsens.csv` 的 `n_seq` 顯示 11 位 Xsens 受試者約有 100 個 unique clips；383 個檔案是三個模型分別計算後的 model–clip rows。正式實驗的 coverage 以 unique clip 為單位：11 位受試者約 100 個 clips，80% coverage 約 80 個 clips；精確數字由 sequence table 計算並凍結。先前草案的「383 × 0.8 ≈ 306 clips」把 model–clip rows 當成 clips，必須修正，且簡報與共識書不得再使用 306 這個數字。

**切分**：

- Outer loop：LOSO，11 折（只用有 Xsens 的 11 位）。
- 每位受試者的所有 clip 只能出現在訓練或測試其中一邊。
- Xsens 只用於標籤與評估，不作為 inference 特徵。
- 主要前處理參數固定；替代參數只在訓練折內選定，測試折不動。
- 正式跑之前凍結 split 檔與雜湊；跑完不改。

**主要終點**：subject-level cadence vs Xsens（n = 11）。

- MAE（steps/min）。
- Pearson r。
- Bland–Altman bias 與 95% limits of agreement。
- Worst-case subject MAE。
- 80% coverage MAE（共用 retained clips）。
- False-confidence rate。
- 校準 Spearman ρ。

**比較集合**：

- 主要比較表使用「三個模型都有有效 cadence」的 complete-case clips；pilot 全資料的三是模型交集是 116 clips，11 位 Xsens 子集另計。
- 所有方法在同一批 complete-case clips 上比較，避免某方法因為缺少某些 clips 而看起來特別好。
- Coverage 與 gate 的描述性分析可以用所有至少有一個模型的 clips；但主要 MAE 表必須註明 complete-case，且不得把不同 clip 集合的 MAE 直接比較。
- 若 11 位子集的 complete-case 少於 60 clips，80% coverage 只剩不到 48 clips；此時以 coverage–error 曲線為主要呈現，不硬宣稱 80% coverage 的點估計。

**100% coverage**：所有 complete-case clip 強制輸出，flags 只記錄不用於排除。G1 用這個結果。

**80% coverage**：

- 依 gate 的預測誤差由低到高排序，保留 80% 的 unique clips；11 位 Xsens 受試者約 100 個 clips，保留約 80 個。精確數字由 sequence table 計算並凍結，不以 383 個 model–clip rows 代替。
- 若 ESS 與 common-mode gate 移除超過 20%，eligible clips 少於 target：記 `coverage_shortfall=true`、`actual_coverage = retained / n_clips`；`primary_clip_keys` 再移除保留 < 50% 的受試者，`primary_coverage` 為剩餘比例。此時不以「80% coverage」宣稱點估計，G2 標記 not estimable 或改以 achieved coverage 報告，主要呈現改為 coverage–error 曲線。
- 排序分數 `predicted_error_steps_min` 是各模型 `σ̂` 的權重加權平均 \(\sum_m w_{i,m}\hat{\sigma}_{i,m}\)；它只用來排序 clip 與建構 retained set，不是融合 cadence 的校準誤差。
- 所有方法使用同一批 retained clips；主要統計使用 `primary_clip_keys`，不得把被排除受試者的 clips 留在主要結果裡。
- Secondary analysis：各方法用自己的 confidence 選 clip，當作對照，不與主要結果混在一起。
- Oracle 只當上限，不列入 80% coverage 的主要比較。

**False-confidence rate**：

- 分母：三個模型都有 cadence，且三者對 Xsens 的絕對誤差都 > 5 steps/min 的 clips。
- 分子：上述 clips 中，gate 仍判定可靠（ESS ≥ 2.0 且無 `common_mode_risk`）的數量。
- 比率越低越好；同時報告分子、分母與 n。

**校準**：

- 預測 \(\hat{\sigma}_{i,m}\) 與實際 \(|c_{i,m}-c^{\mathrm{ref}}|\) 的 Spearman ρ。
- 校準圖：依預測值分箱，畫預測 vs 實際中位數與 IQR。
- 同時報告 within-subject centered ρ；若 overall ρ 達標但 within-subject ρ 接近 0，結論降級為「主要區分受試者，而非 clip」，不得說能預測「這一次」的誤差。

**統計**：

- Paired Wilcoxon signed-rank，對每位受試者的絕對誤差比較 P2 vs Median3、P2 vs Detectron；n = 11，報告 exact p。Zero differences 依 `zero_method="wilcox"` 丟棄並記錄 `n_nonzero`；`reject_after_holm` 的判準是 adjusted p ≤ 0.05，不是拿 raw p 與 adjusted p 相比。
- Subject-level bootstrap 10,000 次，95% percentile CI；用於 MAE、MAE 差異、相關係數差異。
- H1b-1 的 clip-level 相關用 subject-clustered bootstrap，不把 287 個觀測當獨立樣本。
- 每個 family 內做 Holm 校正；報告效果量與 CI，不把 p < .05 當唯一結論。
- 缺失資料：Xsens complete-case；83 個缺 `RAnkle_conf` 的檔案做 sensitivity；不插補 cadence。

**實作定義（ticket 05 凍結）**：

- 受試者估計值 = 該受試者在被評估 clip 集合內的 clip cadence 中位數；MAE 是 11 位受試者絕對誤差的平均，不是 clip 誤差的平均。
- 主要比較的 complete-case 集合是三個模型都有有效 cadence 的 88 個 clips、11 位受試者；100% coverage 的方法全部使用這批 clips，n 與 clip keys 寫進結果。
- 80% coverage 主要統計使用 `primary_clip_keys` 與 complete-case 的交集：53 個 clips、9 位受試者（OAW13、OAW14 排除）。80% 數值只作為描述性結果，不當成 80% 點估計。
- Gate 狀態只有 `pass`、`fail`、`not_estimable`。`coverage_shortfall=true` 時 G2、S1、S2 一律 `not_estimable`，即使描述性數值低於門檻也不改判；G1 與 G4 照常判定。
- G3 保留 1/1 分母，標記 fail，不因樣本小改成 `not_estimable`，也不做事後調整。
- Coverage–error 曲線的 universe 是主要受試者（排除 OAW13、OAW14）的 complete-case clips：75 個 clips、9 位受試者；eligible clips 依 `predicted_error_steps_min` 排序，target 以 universe 為分母（20%、30%、40%、50%、60%，上限為 eligible 數），另加 all-clips 與實際 gate primary set 兩點。Ranked 點只使用被選中的 clips，故 `n_subjects` 可能少於 9，逐點記錄。
- B6 使用原始踝關節 confidence 加權平均；任一模型缺 confidence 或 confidence 總和為 0 時，該 clip 改用等權重並記入 `fallback_clip_keys`。TOAGA 有 7 個 clips（皆為 OAW02）使用等權重；總和為 0 的除零保護未觸發。
- 每個 gate 與決策代碼寫進 `results/internal.json`；失敗的 gate 不得移除，也不得用不同 clip 集合的 MAE 互相比較。

**敏感度**：

1. 排除 83 個缺 `RAnkle_conf` 的檔案。
2. 不重採樣、使用原始時戳。
3. 分 view（top／bottom）與 direction（front／back）。
4. Leave-one-model-out：只用兩個模型融合。
5. 替代濾波與峰值參數（見 D7）。
6. 排除 cadence > 160 的 clip，確認結論不是離群值驅動。
7. Weighted mean vs weighted median。
8. model ID one-hot 與 mixed-effects（只當 sensitivity）。

### D11. 外部驗證

**定位**：external transport pilot，不是 confirmatory external validation，也不是高齡者專屬的外部驗證。Health&Gait 不是高齡者專用資料集；它只能回答「跨資料集、跨相機、跨年齡層的可攜性」。

**資料**：Health&Gait，398 位參與者、1,564 段影片、26.8 GB、27 個分割檔；影片 960×540、30 Hz；OptoGait 提供 cadence、step、stride、speed；分為 usual gait speed（UGS）與 fast gait speed（FGS）。

**抽樣**：

- 40 位參與者 × 2 段（1 段 UGS＋1 段 FGS）= 80 clips。
- 依性別與年齡分層；優先使用官方 Age／Sex partitions，若不可用則用 <40、40–59、60–79、≥80 分層，按可用人數比例分配。
- 隨機種子、參與者 ID、clip ID 在推論前凍結，寫進 manifest 與雜湊；不得在看到結果後改抽樣。
- 以全量下載為預設（26.8 GB、27 個分割檔）；若分割檔可獨立解壓且只需部分 clips，才採部分下載。下載範圍、檔案清單與雜湊寫進 manifest。

**模型**：

- AlphaPose：使用官方 released JSON；不重跑，除非格式無法對齊。
- OpenPose：對原始影片推論，輸出 COCO 17 keypoints。
- Detectron2：對原始影片推論，輸出 COCO 17 keypoints。
- 三個模型都映射到共同的 COCO 17 骨架：OpenPose BODY_25 與 AlphaPose 的原始格式先轉成 COCO 17；踝關節使用 index 15/16，事件偵測用 image-y。
- 模型版本、weights、config、推論參數全部寫進 manifest。
- 用一個小型 keypoint mapping fixture 測試三個格式的轉換，確保左右腳與 y 軸方向一致。

**步行窗口**：

- OptoGait 感測器 bbox 未公開，無法完全重建官方 6 公尺窗口。
- 主要分析：每個 clip 的中央 80% 時間窗；用 pose 軌跡確認中間段是穩定前進。
- 敏感度：全段、中央 60%。
- 三個窗口都報告 cadence MAE 與 r；若結論一致，窗口限制不致命；若不一致，如實報告。

**終點**：

- Cadence MAE（steps/min）與 Pearson r，整體與 UGS／FGS 分開。
- P2 vs Detectron（TOAGA 上固定的最佳單一模型）與 Median3。
- S3：P2 不劣於固定最佳單一模型；理想是 MAE 至少低 10%。
- Paired bootstrap CI；同時報告 worst-case participant。
- 不把 Health&Gait 的 OptoGait 標籤用於訓練或特徵標準化；P2 的係數與門檻在 TOAGA 凍結。

**Fallback**：

- 若 Day 10 前 OpenPose／Detectron2 或 80 clips 未完成，降級為 AlphaPose-only 的 40 位 cadence 比較。
- 降級時仍在簡報與共識書寫清楚：多模型外部驗證未完成，不能宣稱 P2 的跨模型可攜性。
- 不把 AlphaPose-only 的結果說成「三模型外部驗證」。

### D12. 壓力測試

不需要新資料，使用現有 TOAGA clips 與合成擾動。區分兩類：

- **pose-level 擾動**：時間窗位移、通道時移、掉幀、jitter、缺值；只需要 pose CSV。
- **image-level 擾動**：遮蔽、模糊、亮度變化；需要影片。若 TOAGA 影片未下載，這些測試在 Health&Gait 的 80 clips 上做，或在 TOAGA 可得影片的子集上做；不得用 pose-only 資料假裝做過 image-level 測試。

| 測試 | 操作 | 指標 | 目的 |
|---|---|---|---|
| 時間窗位移 | 分析窗口起點平移 ±0.5、±1.0 s | cadence 變動、MAE 變動 | 檢查結果是否依賴窗口切法 |
| 通道時移 | 左／右踝訊號相對位移 ±0.1、±0.2、±0.3 s | step-time 分布變動、cadence 變動 | 模擬相機與感測器的同步誤差 |
| 濾波敏感度 | 0.4–4／0.5–4／0.6–4 Hz | cadence MAE、排名穩定度 | 檢查帶通選擇的影響 |
| 峰值敏感度 | 分離時間 0.4／0.5／0.6 s（30 Hz 下 12／15／18 frames）；prominence 0.2／0.3／0.4 SD | 事件數、cadence MAE | 檢查事件規則的影響 |
| 重採樣 | 原始時戳 vs 30 Hz 網格 | cadence MAE | 檢查重採樣是否改變結論 |
| 合成遮蔽 | 遮蔽踝 ROI 20／40／60% 幀 | cadence error、abstain rate、common-mode flag rate | 檢查共同失效旗標 |
| 合成抖動 | 加 Gaussian noise σ = 1／2／4 px | 同上 | 檢查追蹤不穩 |
| 合成模糊 | Gaussian blur σ = 1／2／3 | 同上 | 檢查清晰度訊號 |
| 掉幀 | 隨機移除 10／25／40% 幀 | 同上 | 檢查時間取樣敏感度 |
| 亮度變化 | ±20／40% 亮度 | 同上 | 檢查影像品質訊號 |

規則：

- Clean 與 corrupted 的結果並列，不只看 corrupted 的絕對值。
- Common-mode 旗標率在 corrupted 條件下應上升；若沒有上升，旗標設計失敗，如實報告。
- 壓力測試是描述性與敏感度分析，不新增成功 gate；但 G3 的 false-confidence rate 仍以主要實驗為準。

### D13. `src/` 遷移與階段邊界

目前 `src/gait_analysis/` 只有空的 package；pilot 程式在文件目錄，不能作為正式結果來源。三週內把方法搬到 library，pilot 只留 exploratory wrapper。

模組與責任：

| 模組 | 責任 | 主要 typed models |
|---|---|---|
| pose sequence | 載入與驗證 pose CSV；時間單調、必要欄位、confidence | `PoseSequence`, `PoseValidationError` |
| preprocessing | 重採樣、缺值內插、帶通 | `PreprocessConfig`, `PreprocessedSignal` |
| events | 峰值、ACF、stride 區間、clip／subject cadence | `EventConfig`, `SideEvents`, `GaitEvents`, `ClipCadence`, `SubjectCadence` |
| parity | 與凍結 pilot 對帳、逐 clip 差異、通過條件 | `PilotReference`, `ParityTolerances`, `ParityReport` |
| reliability | 四特徵、ridge、\(\hat{\sigma}\) | `ReliabilityFeatures`, `ReliabilityModel`, `ReliabilityPrediction` |
| fusion | 權重、weighted median、ESS、common-mode | `FusionConfig`, `FusionResult`, `QualityFlags` |
| evaluation | LOSO、coverage selection、bootstrap、指標 | `EvaluationConfig`, `EvaluationResult` |
| manifest | commit、config、模型、輸入與輸出雜湊 | `RunManifest` |

規則：

- 每個 stage 有 typed input／output；不用 raw dict 跨 stage。
- 每個 stage 接受 explicit config；不從環境或當前工作目錄讀預設值。
- 純函數負責幾何、事件、聚合；I/O 只在邊緣。
- 缺失值用 `None` 加原因，不用 `-1` 或 `0` 當 sentinel。
- 失敗時回傳帶 stage 名稱的 typed error；不可用輸入 fail closed。
- 不沉默內插、平滑或丟幀；所有處理都要在 config 與 manifest 記錄。
- Pilot 程式可以 import library，但不得再產生最終簡報數字。

若 W1 搬遷拖累進度：

- 優先保 P2 與 G1；事件偵測可暫時留在 pilot，但最終數字仍必須由 library 重跑。
- 不得用「pilot 已經跑過」當成最終結果；簡報必須標明數字來源。

### D14. 依賴與環境

目前 `pyproject.toml` 的 dependencies 是空的；pilot 使用 numpy、pandas、scipy、matplotlib，簡報使用 python-pptx，但都沒有宣告。這是可重現性的缺口。

- 用 `uv add` 加入：`numpy`、`scipy`、`pandas`、`matplotlib`、`python-pptx`。
- 更新 `uv.lock`；`pyproject.toml` 與 `uv.lock` 一起 commit。
- Ridge 用 numpy 的閉式解實作，避免為了四個特徵新增 scikit-learn；若要做 isotonic-calibrated sensitivity，再評估是否加入 scikit-learn。
- Python 3.12；不得引入 pip、poetry、conda 或第二個 lockfile。
- LaTeX（`pdflatex`、`pdftoppm`）與 Draw.io 是 build-time 工具，不是 Python runtime 依賴；版本與指令寫進 README／manifest。
- 新 `src/` 與 `tests/` 必須通過 `ruff check`、`ruff format --check`、`pytest`；`docs/proposal-2026-11-18` 仍維持 ruff exclude。

### D15. 可重現性與 manifest

每個正式 run 必須記錄：

- Git commit。
- Config 內容與 config hash。
- 輸入資料集版本與檔案雜湊（TOAGA pose 檔；Health&Gait clip IDs 與下載檔雜湊）。
- 模型名稱、版本、weights／config。
- Python 版本、`uv.lock` hash、關鍵套件版本。
- 隨機種子。
- 開始／結束時間、執行者、機器（CPU／GPU）。
- 輸出檔的 SHA256。
- Quality flag 統計與缺失資料覆蓋率。

規則：

- 所有結果 JSON 帶 `run_id`；簡報只讀一份由 library 產生的結果 JSON，不硬編碼數字。
- 同一輸入與 config 重跑，數值必須在 \(10^{-9}\) 內一致；若不一致，先查隨機性或非確定性，不直接寫入結果。
- `MANIFEST.md` 記錄 build script、PPTX、PDF、圖表、`.tex`、`.drawio` 的 SHA256 與重建指令。
- PPTX 每次重建 SHA256 都會變（python-pptx 時間戳）；manifest 必須在最後一次 build 後更新，更新後不再重建。
- PDF 由 LibreOffice headless 產生；PDF 與 PPTX 被 `.gitignore` 忽略，不進 git；manifest 只記錄雜湊。

### D16. 三週工作包與 fallback

以 15 個工作天計。

| 週次 | 天數 | 工作 | 產出 | Gate |
|---|---|---|---|---|
| W1 | Day 1–5 | 把 cadence／事件／可靠度搬進 `src/`，加 typed models 與測試；實作 P2；跑 LOSO、100% 與 80% coverage | 可重現 pipeline、P2 結果、測試 | **W1 gate**：P2 的 G1–G4 結果出來；`pytest` 綠 |
| W2 | Day 6–10 | Day 1 背景下載 Health&Gait；建 OpenPose／Detectron2；關節對齊；中央 80% 窗口；40 位 × 2 段外部驗證；壓力測試 | 外部結果、壓力測試表 | **W2 gate**：80 clips 跑完；外部 MAE 與 CI 出來；失敗則如實記錄 |
| W3 | Day 11–15 | 重寫共識書、QA、README；產生 `.drawio`／`.tex`；重寫 23 頁簡報；轉 PDF、逐頁檢查；manifest、secrets、commit／push | 23 頁 PDF／PPTX、同步文件、manifest | **W3 gate**：23 頁無溢出；所有 gates 綠；可重現 |

關鍵路徑與 fallback：

- Health&Gait 下載（26.8 GB）與三條推論管線是關鍵路徑；Day 1 就開始背景下載。
- TOAGA 影片的可得性在 W1 Day 1 確認；若不可得，common-mode 直接採 3 訊號版本，並把 image-level 壓力測試移到 Health&Gait 子集，不佔用 W1 的模型時間。
- Day 10 前外部驗證未完成：降級為 AlphaPose-only 40 位 cadence 比較；在限制頁如實寫明。
- W1 搬遷拖累：優先保 P2 與 G1；事件偵測可暫留 pilot，但最終數字必須由 `src/` 重跑。
- P3 光流不實作；沒有 fallback，也不需要 fallback。簡報只寫原理與 protocol。
- 若 Health&Gait 下載或推論完全不可行：外部驗證整段標記為「未完成」，不拿 TOAGA 的結果冒充外部驗證。

分工：

- AI 負責研究、開發、實驗、分析、圖表與文件草稿。
- R1／R2 負責決策、臨床與研究判斷、資料授權確認、最終審閱。
- 不新增收案、不派人收集資料；只使用現成公開資料集。

### D17. Negative result 與決策規則

成功門檻在跑實驗前凍結，不得事後修改。

| Gate | 條件 | 依據 |
|---|---|---|
| **G1（主要）** | P2 在 100% coverage 的 subject-level MAE ≤ 1.20 | Median3 是 1.41；1.41 × 0.85 ≈ 1.20，預先指定 ≥15% 改善 |
| **G2（selective）** | P2 在 80% coverage 的 MAE ≤ 1.00 | 共用 retained clips；不靠挑簡單 clip 取巧 |
| **G3（安全）** | False-confidence rate ≤ 10% | 三個模型都錯 > 5 steps/min 時，gate 仍說可靠的比例 |
| **G4（校準）** | 預測誤差與實際誤差的 Spearman ρ ≥ 0.30 | 低標；0.60 列為 exploratory，不當通關 |
| **S1（stretch）** | 80% coverage MAE ≤ 0.93 | 追平 Detectron 的 100% coverage |
| **S2（stretch）** | 最差受試者 MAE ≤ 3.0 | Detectron 目前最差是 2.95 |
| **S3（stretch）** | Health&Gait 上 P2 不劣於 TOAGA 固定的最佳單一模型；理想 ≥10% 更好 | 直接回答跨資料集可攜性 |

決策規則：

| 情境 | 結論 | 行動 |
|---|---|---|
| G1–G4 通過 | 方法成立 | 以 P2 為主要貢獻；S1–S3 照實報告 |
| G1 通過、G2 失敗 | 融合有效，但 abstain 沒有帶來好處 | 保留 G1；分析 gate 排序與 coverage 曲線；不宣稱 selective prediction 成功 |
| G1 失敗、G4 通過 | 可靠度可預測，但融合策略不足 | 保留可靠度估計為貢獻；fusion 降級；分析權重與 weighted median |
| G1 失敗、G4 失敗 | 核心假設不成立 | 負面結果；報告為什麼 confidence 與共識都不能預測誤差 |
| P2 贏 Median3 但輸 Detectron | 融合有改善，但沒有打敗強單模型 | 定位為「不知道哪個模型最好時仍接近最佳」＋ abstain；不假裝打敗 Detectron |
| P2 輸 Median3 | 融合沒有價值 | 如實寫 negative result；不調參重跑；不挑指標 |
| S3 失敗 | 外部可攜性不足 | 報告 boundary condition；分析相機、窗口、族群、模型差異 |

其他規則：

- 不做 post-hoc gate 調整；若確有必要修改，另開一個明確標記的 exploratory analysis，並與主要結果分開。
- 不刪除失敗的 run；manifest 保留所有 run_id。
- 不在簡報中只放通過的指標；失敗的 gate 也要出現在結果表或限制頁。
- Negative result 的寫法是學術貢獻，不是自嘲，也不是行銷。

### D18. 簡報建置與逐頁 QA

- 使用 python-pptx，16:9（13.333 × 7.5 in）。
- 色彩：PAPER `#F6F4EF`、INK `#16181D`、TEAL `#0B4F4A`、ORANGE `#A32B1A`、GOLD `#4A4E54`、MUTED `#3F4348`、RULE `#CFC9BB`。不使用純黑，不使用未定義的隨機色。
- 字型：系統繁中字型堆疊（Noto Sans CJK TC／Microsoft JhengHei／PingFang TC）；不匯入新字型。
- 字級：標題 26–30 pt；本文 16–20 pt；表格 12–16 pt；來源註 10–12 pt。本文不得小於 16 pt。
- 每頁固定元素：章節 kicker、標題、一句 takeaway、內容、來源註、頁碼、footer「2026-11-18 提案技術規格書 v2.0」。
- 表格：第一列為表頭；數字右對齊；單位寫在欄名或表格註；不使用顏色作為唯一區分。
- 圖片：300 dpi PNG；設定 alt text；caption 與來源註；不拉伸變形。
- 每頁至少有一個視覺元素（圖、表、公式或流程圖）；標題頁與結論頁除外。
- 不用 PowerPoint 的自動縮字；手動調整版面，必要時拆頁或縮短文字。
- Build 順序：資產 → 簡報 → PDF → 23 頁 PNG 預覽 → 逐頁檢查 → 修正 → 重建 → manifest。
- 逐頁檢查清單：
  - 頁碼與頁數正確（23）。
  - 標題不是問句、口號或浮誇詞。
  - 沒有文字溢出、重疊、被裁切。
  - 沒有空白頁、缺圖、缺公式。
  - 每個公式有符號表。
  - 每個圖有 caption、單位、來源。
  - 每個數字與結果 JSON 一致。
  - 沒有 "TBD"、"待補" 或推測數字（最終版）。
  - 沒有 banned phrase。
  - 對比表包含 MAE 與 Pearson r。
  - 限制頁包含樣本、同步、窗口、場域、共同失效與臨床邊界。
- 自動檢查：
  - 幻燈片數 = 23。
  - Banned phrase 清單掃描。
  - 公式 PNG 與圖表 PNG 存在。
  - 結果 JSON 的 key 與簡報數字對應。
  - PDF 頁數 = 23。
- 可讀性：在 100% 與 150% 縮放、以及 1024 px 寬的預覽下檢查；投影時本文至少 16 pt。

### D19. 資料治理與隱私

- 只使用公開資料集：TOAGA（CC0）與 Health&Gait（依官方 DUA）。
- 不將影片、frames、pose dumps、embeddings、model checkpoints 或個資放進 repo。
- Health&Gait 的 clip-level 結果只在本機保存；repo 只放聚合數字與不含識別資訊的 manifest。
- TOAGA 的受試者編號是公開資料集的一部分；仍不使用姓名、生日、病歷號或絕對路徑。
- 原始資料唯讀；所有衍生檔可從 raw＋code＋config 重新產生。
- 不把 participant data 貼進 prompt、issue、commit message 或 chat。
- 每次交付前跑 secrets scan；確認 `git status` 沒有資料檔。
- 文件與簡報不宣稱診斷、跌倒預測、治療效果或臨床療效。

### D20. 完成定義

三週計畫結束時，必須同時滿足：

1. 23 頁技術規格書 PPTX 與 PDF 存在；PDF 頁數為 23；逐頁檢查通過。
2. 共識書、QA、README、pilot README、MANIFEST 全部更新到 v2.0，數字與簡報一致。
3. P2 在 `src/gait_analysis/` 實作完成；有 typed models、config、quality flags 與測試。
4. TOAGA 內部實驗跑完；G1–G4 與 S1–S3 如實報告；100% 與 80% coverage 分開呈現。
5. Health&Gait 外部 transport pilot 完成 80 clips，或依 fallback 如實記錄未完成。
6. 壓力測試完成；clean 與 corrupted 的結果並列。
7. 所有最終數字由 library run 產生；manifest 記錄 commit、config、模型、輸入與輸出雜湊。
8. `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
9. `node scripts/check-tracked-secrets.cjs` 通過；`git status` 沒有 participant data、影片、frames 或 secrets。
10. 文件與簡報沒有 banned phrase、反問句、驚嘆號或未定義公式。
11. 最終 build 後更新 MANIFEST 的 SHA256；更新後不再重建。
12. commit＋push 完成；post-commit gate 通過。

---

## Testing Decisions

本 feature 包含 pipeline、幾何、事件偵測與指標計算，因此需要測試。測試集中在 stage 的公開介面，不測試 private helper，也不 mock 內部 stage。

### 測試 seam

優先使用既有的 stage 邊界；理想上只有一個 end-to-end seam：

1. **Preprocessing → events → cadence**：用合成訊號測試完整前處理與事件鍵。
2. **Reliability → fusion**：用已知特徵與權重測試 \(\hat{\sigma}\)、weighted median、ESS、abstain。
3. **Evaluation**：用小型 fixture 測試 LOSO、80% coverage 的共用 retained set、subject 保留率。
4. **Common-mode**：用已知四分位 fixture 測試旗標規則。
5. **External mapping**：用三個模型格式的 keypoint fixture 測試共同骨架轉換。

### 單元測試

- **Preprocessing**：
  - 30 Hz、20 s、1.0 Hz 正弦波＋0.1 Hz 漂移＋雜訊 → 帶通後峰值間隔約 1.0 s。
  - 缺值 20% → 內插後事件數與完整訊號接近；confidence 不被內插。
  - 單一缺值 → 在網格上填補後峰值位置不偏移；補值不改變 `left_nan_source_frac` 與 `left_edge_fill_grid_frac` 的定義。
  - 非單調時間 → typed error。
  - 空訊號 → fail closed。
- **Events／cadence**：
  - 已知 1.0 Hz 雙側訊號 → cadence 120 steps/min（容差預先指定，例如 ±1 step/min）。
  - 非週期性雜訊 → `no_periodicity`。
  - stride 超出 0.5–2.5 s → `invalid_events`。
  - 每側事件數 < 3 或 pooled stride intervals < 4 → `invalid_events`。
  - `peak_min_separation_s` 依 `target_hz` 換算；30 Hz 下 0.5 s 對應 15 frames。
- **Parity**：
  - 小型 fixture 完全一致 → 所有 checks 為真。
  - dirty tree、未分類或重複的 pose 檔、排除清單不一致、可比對受試者數不足 → `passed` 為假。
  - subject 差異 >1.0、subject-level MAE 差異 >0.3、缺少受試者×模型、空 clip 集合 → `passed` 為假，且失敗原因可在 `checks` 個別定位。
  - 逐 clip 差異與 warning 清單保留在 `ParityReport`，不因 subject-level 通過而消失。
- **Reliability**：
  - 四個特徵的方向與數值在 fixture 上正確。
  - Ridge 的閉式解與 numpy 線性代數在小型 fixture 上一致（容差 \(10^{-6}\)）。
  - \(\hat{\sigma}\) 非負；四個特徵的迴歸係數方向與預期一致（在標準化特徵下檢查）。
- **Fusion**：
  - Weighted median：值 `[1, 2, 100]`、權重 `[1, 1, 0.01]` → 2。
  - ESS：均等權重 3 個模型 → 3；一個模型權重接近 1 → 接近 1。
  - ESS < 2 → abstain。
  - Common-mode：4 個訊號中 2 個最差 → flag；1 個 → 不 flag。
- **Evaluation**：
  - LOSO fixture：測試受試者 ID 不在訓練折。
  - 80% coverage：10 個 clips → 8 個 retained；所有方法拿到同一組。
  - 某位受試者保留 < 50% → 被標記並從主要統計排除。
  - Bootstrap 固定 seed → 相同 CI。
- **External mapping**：
  - AlphaPose、OpenPose、Detectron2 的 ankle keypoints 映射到同一 index；左右腳不交換；y 軸方向一致。
- **Deck checks**：
  - 23 張投影片。
  - 每個公式 PNG 存在且有符號表。
  - 每個結果表數字與結果 JSON 一致。
  - Banned phrase 掃描為空。
  - 沒有 "TBD" 或空白 placeholder。

### Golden fixture

- 一個 30 Hz、20 s 的合成雙側步態序列：左／右踝各 1.0 Hz、相位差 0.5 s；加入 0.1 Hz 漂移與固定 seed 的雜訊。
- 已知 cadence = 120 steps/min；事件數 = 20 per side；預期 stride = 1.0 s。
- 預期值由手算與公式而來，不是由實作反推。
- 測試容差寫在測試檔：cadence ±1 step/min；事件時間 ±0.05 s。
- 另加一個缺值版（20% 缺失）與一個非週期版，測試 flags。

### Prior art

- 目前 pilot 沒有測試；新測試是第一個 pipeline 測試層。
- 參考既有 repo 的 pytest 設定（`testpaths = ["tests"]`、`pythonpath = ["src"]`），不新增測試框架。
- 測試檔放在 `tests/`，依 stage 命名；不把測試放進 `src/`。

### 指令

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

另加：

```bash
# 簡報頁數與 placeholder 檢查
python scripts/check_deck.py

# secrets
node scripts/check-tracked-secrets.cjs

# 資料與 git 狀態
git status --short
```

（`check_deck.py` 是本次新增的 build check；若最後決定用其他名稱，以實作為準，但功能不變。）

---

## Out of Scope

- 不新增收案、不招募參與者、不派人收集資料、不跑新的 IRB。
- 不實作 P3 光流補位；只寫定義、原理、啟用條件與 protocol，不進結果表。
- 不把 H3 臨床關聯當成三週的終點；pilot 的臨床相關只保留為描述性背景，不宣稱療效或診斷。
- 不做 3D 關節角、完整身體運動學、步長／步寬的絕對尺度驗證。
- 不做跨視角同步驗證；TOAGA top／bottom 未同步。
- 不做 event-by-event 的 Xsens 配對；相機與 Xsens 未同步。
- 不做 Health&Gait 全量 398 位；只做 40 位 × 2 段。
- 不用 Health&Gait 的標籤訓練或調參；P2 在 TOAGA 凍結後直接 transport。
- 不新增第四個姿態模型；只比較 AlphaPose、OpenPose、Detectron2。
- 不建立 web UI、資料庫或臨床部署系統。
- 不重寫 `講稿_8分鐘.md` 與 `兩天執行清單.md`；README 標記為 superseded。
- 不把 PPTX／PDF 放進 git；只放 manifest 雜湊。
- 不修改 raw data；不把 participant data、影片、frames、pose dumps 或 secrets 放進 repo。

---

## Further Notes

### 已知限制（必須在簡報與共識書同步）

1. TOAGA 只有 14 位受試者、11 位 Xsens 可用；n = 11 的統計功率有限。
2. 相機與 Xsens 沒有同步；只能比較聚合 cadence，不能做 event-by-event。
3. Top／bottom 兩機位沒有同步；不能做跨視角一致性。
4. 83/394 個 pose 檔案缺 `RAnkle_conf`；需要敏感度分析。383 是可用 pose 檔案數，不是 unique clip 數；coverage 以 unique clip 計算。
5. 11 個 pose 檔案因 `no_periodicity` 排除；排除規則要如實寫，且不要說成 11 段獨立影片。
6. 沒有相機校正；cadence 是 scale-invariant，所以可當 primary；步長、步寬不在 primary。
7. Pilot 是描述性分析，沒有訓練／測試切分、沒有調參；不能當 out-of-sample 效能。
8. Health&Gait 不是高齡者專用資料集；外部驗證只能說是 transport pilot。
9. OptoGait bbox 未公開；中央 80% 窗口是最小假設的作法，不是官方窗口。
10. P3 光流未實作；只能寫原理與 protocol，不能說「已驗證」。
11. H3 臨床關聯不在三週終點；不能把 pilot 的 correlation 當成融合有效的證據。
12. 3 週時程具有高執行風險；Health&Gait 下載與三條推論管線是關鍵路徑。
13. TOAGA 影片未下載；common-mode 的清晰度訊號與 image-level 壓力測試可能只能用 3 訊號版本或 Health&Gait 子集。實作時必須先確認影片可得性，並如實標記 `sharpness_unavailable`。

### Health&Gait 的實際結構

- 全量 26.8 GB、27 個分割檔；官方 `dataset_samples.zip` 只有 PA000 一位，且沒有原始影片，只有 pose、silhouette、segmentation、optical flow。
- 要跑 OpenPose 與 Detectron2，必須下載原始影片；影片 960×540、30 Hz。
- OptoGait 的 bounding boxes 未公開；官方程式需要 `sensors_path`，但資料集沒有提供。
- 因此中央 80% 窗口是必要的替代方案；三個窗口的敏感度分析是必須的。

### 文件與版本

- 所有文件使用 v2.0、2026-11-18、同一個標題。
- 舊的 20 頁簡報、8 分鐘講稿、兩天清單不再作為承諾；README 明確標示。
- 若委員要求保留舊標題，應在 v2.0 的 Further Notes 記錄原因，但文件語氣仍照 D4 執行。

### 開放決策（預設值）

- **Health&Gait 年齡分層**：優先使用官方 Age partitions；若不可用，使用 <40、40–59、60–79、≥80，按可用人數比例分配。預設不因高齡者人數不足而放寬分層。
- **Calibrated confidence-weighted baseline**：列為 optional sensitivity；若 W1 有餘裕才做，不影響 G1–G4。主要表只放 raw confidence-weighted。
- **8 分鐘口頭報告**：本次不重寫；若需要，另做一份 8–10 分鐘的短講稿，不與 23 頁技術規格書混用。
- **Model ID one-hot**：只用在 sensitivity；若主模型 calibration ρ 不足，先檢查特徵與資料，不直接加特徵。
- **Weighted mean sensitivity**：與 weighted median 並列報告，但不改變主要方法。

### 名詞

- **Cadence**：steps/min；本研究的 primary endpoint 是 subject-level cadence。
- **Stride**：同一側連續兩個事件的時間；cadence = 120 / stride。
- **Clip**：一段受試者步行片段；同一個 clip 可以有多個模型的 pose 檔案。abstain 與 coverage 的單位是 clip，不是 model–clip row。
- **Coverage**：被保留的 clips 比例；80% coverage 是主要操作點。
- **Abstain**：gate 判定不可靠時不輸出單一 cadence；在 80% coverage 排除，在 100% coverage 只加旗標。
- **Common-mode failure**：多個模型因同一影像或追蹤問題一起失效。
- **ESS**：有效樣本數；用來判斷融合是否有足夠的獨立證據。
- **Transport pilot**：把在一個資料集訓練的方法套到另一個資料集，只做有限度的可攜性檢查，不是 confirmatory validation。
- **Quality flag**：machine-readable 的品質警告；不得被報表隱藏。

### 參考文獻方向

- TOAGA：高齡者、兩機位、三個姿態模型、Xsens 子集。
- Health&Gait：398 位、1,564 段影片、OptoGait、AlphaPose 官方輸出。
- OpenPose：Part Affinity Fields；confidence 是偵測分數。
- AlphaPose：top-down pose estimation。
- Detectron2：偵測與姿態估計框架。
- Farnebäck／RAFT：光流原理與深度光流；本階段只寫 protocol。
- Bland–Altman、Wilcoxon、bootstrap：評估與統計方法。

### 最後原則

這份 spec 的目的不是讓簡報顯得專業，而是讓每一個數字都能被追溯、每一個宣稱都能被檢驗、每一個限制都能被看見。若某個決策會提高表面效果但降低可信度，應選擇如實呈現。
