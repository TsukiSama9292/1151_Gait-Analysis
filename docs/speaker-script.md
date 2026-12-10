# 9 分 30 秒口頭報告講稿與 Q&A（570 秒）

- 總預算：570 秒（9:30）＋ 30 秒緩衝。
- 語速模型：每分鐘 220 單位；CJK 字元計 1、Latin／數值 token 計 2。本文 1505 個 CJK 字元，工具估計 570 秒。
- 來源：`results/deck_numbers.json`，run_id `20261210T043844950873Z-ec1eadcb-b4bcc5`，sha256 `be27b88c0b008697510ab9f0cf776dc1f507b9b6ccc77c20ac142d47811bed01`。
- 所有數字由 `deck_numbers.json` 以 placeholder 帶入；講稿不引入新數字。
- 排練狀態：尚未實測；需要報告者人工排練並記錄，工具估算不能代替。

## 時間分配

| 區段 | 秒數 | 目的 |
|---|---:|---|
| 1. 封面 | 5 | 建立題目與邊界，不設區段標題。 |
| 2. 目錄 | 5 | 讓聽眾知道行進方向。 |
| 3. 背景 | 10 | 用一句話界定步頻與測量邊界。 |
| 4. 動機 | 82 | 說明為什麼問題不是模型排名。 |
| 5. 目的 | 40 | 先說要回答什麼，再談為什麼重要。 |
| 6. 方法 | 126 | 先固定分析單位與 gates，再給模型細節。 |
| 7. 三幕 | 193 | 依序回答 RQ1–RQ4，並把不確定性放在數字旁邊。 |
| 8. 最終研究成果 | 73 | 把 transport、checklist 與研究邊界收束成可檢查的條件。 |
| 9. 結論 | 30 | 帶走核心 lesson。 |
| 10. 參考文獻 | 3 | 完整書目與 provenance 留在此頁。 |
| 11. 謝謝 | 3 | 謝謝、Q&A、聯絡方式與邊界提醒。 |

合計 570 秒；另留 30 秒緩衝。

## 逐段講稿

### 1. 封面（5 秒）

晚安，我們報告步頻測量的可信邊界。

### 2. 目錄（5 秒）

封面之後依序前進，從背景走到文獻。

### 3. 背景（10 秒）

步頻是每分鐘步數，是行動能力的核心時序量；本頁只談測量，不是診斷，也不談治療。

### 4. 動機（82 秒）

為什麼這件事重要？步頻是高齡者步態的核心時序量，也是行動能力評估常看的數字；但視覺估計的誤差會沿著管線放大，最後變成看起來很精確、其實有條件的數字。
不同模型可能給出不同答案：代表 clip 的 cross-model range 是 89.23 steps/min，Xsens reference 是 107.14 steps/min。
這不是模型誰比較潮的問題，而是同一測量在不同條件下會變。文獻多只報平均精度，較少報何時不可信、何時該停止。
MAE 是平均絕對誤差，這次 P2 的 MAE 是 1.31 steps/min；但只看平均，會把個體、相機與場域差異藏起來。
所以我們要問的不是哪個模型奪冠，而是哪些條件會讓同一模型變得不一樣。
我們只能說在這個場域、這個族群、這個 pipeline 下，數字才成立。重點。
平均值會把個體差異藏起來，所以用受試者層級的誤差來看，而不是只報總表數字，還要看分布與最差個體。

### 5. 目的（40 秒）

先回答核心問題：視覺步頻測量，在什麼條件下可信？RQ1 問精度，RQ2 問可靠度，RQ3 問敏感度，RQ4 問 cross-camera transport 與 external readiness。先問邊界，再看排名與外推。看證據。
pose estimation 是從 30.00 Hz 的影像估關節點；cadence 是每分鐘步數，代表 clip 的 Xsens reference 是 107.14 steps/min。
RQ1–RQ4 共用相同 gates，避免先結論再挑指標。
交付物是 trust checklist，不是新模型；這不是診斷工具。

### 6. 方法（126 秒）

方法先固定分析單位與 gates，再談模型細節。
資料是 TOAGA：11 位受試者、100 clips，其中 88 clips 是完整三元組，涵蓋 3 個姿勢模型；Health&Gait 只作 single-model portability appendix。
管線每階段有 typed boundary 與 manifest，失敗就回傳具名錯誤，不默默補值。
分析單位是受試者層級，採 participant-level split、固定 gates、participant-clustered bootstrap；test set 在建模前就凍結。
reliability 用 LOSO ridge，特徵是品質訊號，目標是預測絕對誤差排序；stress 跑 35 conditions，看排名與誤差怎麼變。
window 比較 12 conditions 與 paired full-clip reference；event detector 要求 4 stride intervals，且 3 events per side。
校準用留出式共形預測：輪流留出，用其餘受試者的殘差定寬度；低目標與高目標分開報告，重點是命中數與平均寬度。
權重探索只作 exploratory secondary：固定權重、格子搜尋與基因演算法，全部用嵌套留出式評估，選哪個方法依事先規則。
聚焦問題：低目標校準區間能不能至少命中事先定的下限，且平均寬度不超過事先定的上限？
agreement 看 cross-model range、within-subject rho 與 common-mode；common-mode 是共享系統偏差；transport 做 camera-disjoint 的 T1、T2、T3。
隨機性固定 seed，rerun 必須得到相同測量；數字由 deck_numbers.json 管理，deck 與講稿共用相同 canonical report。
外部 harness 缺欄位就 fail closed，也不做外部推論。
gate 門檻事先固定，不事後調整；結果出來時沒有討價還價的空間，對各組一律相同。

### 7. 三幕（193 秒）

成果先看 RQ1。MAE 最低的是 B3 1.23 steps/min、P2 1.31 steps/min、B5 1.32 steps/min；AlphaPose 是 1.78 steps/min，OpenPose 是 9.93 steps/min。
P2 的整體精度值是 1.31 steps/min，未達整體精度門檻 1.20 steps/min，彼此 CI 重疊，差距只有 0.08 steps/min，不能說 B3 顯著奪冠。
個體 worst-subject MAE 是 2.96 steps/min，個體差異大於排名；B3、P2、B5 的差距小於個體差異，排名不是穩定結論。相機分層只做 descriptive，不做推論；平均值不能代表個人。
RQ2 的 calibration bins 不是單調；低不確定度的 bin 仍有誤差，所以 reliability 只能排序，不能當校準。reliability 與 calibration 不同，不能互相替代。
coverage 是可保留的比例：retained 58%（58 clips），primary 53%（53 clips），都低於目標 80%；2 位受試者被排除，選擇性輸出門檻與敏感度項目是 not_estimable。primary MAE 不能當成完整母體表現。coverage 不足是 negative result，不能忽略。
RQ2：overall rho 是 0.37，95% CI 0.26–0.49；可靠度排序門檻的點估計 gate 是 pass，但 CI 跨過 0.30，所以是 weak evidence，不能說 calibration。
校準結果：主要分析 88 clips、受試者 11 位；低目標命中 9 位，平均寬度 5.49 steps/min，門檻是至少 9 位 命中且寬度不超過 5.00 steps/min，所以 supported_too_wide（校準有效，但區間太寬）。
逐人結果只在備份頁：命中 9 位、未命中用文字標示，不只靠顏色；部署寬度 5.84 steps/min 另報，與評估寬度分開。
權重探索是負結果：格子 1.29 steps/min、基因演算法 1.39 steps/min，差異 -0.05 steps/min，信賴區間含無值就說沒有證據更好。
全樣本表面有 231 points，星號是 AlphaPose 0.20 fraction、Detectron 0.80 fraction、OpenPose 0.00 fraction；這只是描述，不作樣本外評估。
權重估計的校準只作 exploratory，保證弱於名目水準，不能宣稱達標。
共同失效門檻看所有模型同向錯的比例；這次只有 1 例，這是警告，不是 abstention 有效的證明，要小心。
個體差異比排名差距更大，所以平均值不能代表每位受試者，也不能代表新受試者。
校準把「能不能用」換成「命中數與平均寬度」，這才是可以檢查、可以事前寫下的承諾。

### 8. 最終研究成果（73 秒）

RQ4 transport 整體 not_supported：T1 not_supported，rho -0.04；T2 not_estimable，coverage 62.5% 低於目標 80%；cross-camera 只換視角，不是 external validation。transport 的 target labels 沒有進訓練，這是 protocol 的要求。不能外推。
trust checklist：先檢查資料長度、缺失、時間窗、模型選擇、跨模型一致、相機與場域，再決定是否報告。這是邊界。
限制：11 位、單一資料集，不能外推；沒有外部多模型資料集，cross-camera 不是 external validation。Health&Gait 只有 AlphaPose、沒有 RGB，effective sample size 不足，不能測 fusion 或 common-mode；checklist 也還沒有前瞻驗證。所以不能說這個 checklist 已經可以臨床使用，這是邊界。
實務檢查先看資料長度與缺失，再看時間窗與模型一致性，最後才決定是否報告。
檢查不過就停，不補數字；停下來也是誠實的檢查結果，要留下紀錄供日後查考。

### 9. 結論（30 秒）

fusion 不是唯一瓶頸，reliability 不等於 calibration，domain 是最上游的條件。信任是條件式的：先檢查邊界，再決定是否報告。下一步是 external test protocol 與前瞻驗證；資料不足時，停止報告比補數字重要。
信任是條件式的：先檢查邊界，再決定是否報告。
資料不足時，停止報告比補數字重要。

### 10. 參考文獻（3 秒）

完整書目與 provenance 見文獻頁。

### 11. 謝謝（3 秒）

謝謝，歡迎問題與討論。

## 問與答

### 1. 為什麼只有 11 位？

TOAGA 釋出的參與者比可分析母體多，但只有 11 位 有 Xsens reference，完整三元組是 88 clips／100 clips。這是可分析母體，不是我們挑掉的結果。小樣本讓 CI 變寬，所以我們把個體與不確定性一起報。

**邊界句：** 不能說這 11 位代表所有高齡者。

### 2. cross-camera transport 為何不是 external validation？

它只換相機視角，資料集、reference、protocol 都相同；participant 是 disjoint，但場域沒有換。整體結果是 not_supported：T1 not_supported，rho -0.04；T2 not_estimable，coverage 62.5%，低於目標 80%。external validation 需要新的資料集、新的場域與獨立 reference。

**邊界句：** 我們只能說在 TOAGA 內，相機視角 transport 未獲支持。

### 3. P2 為何沒有贏？

P2 的 MAE 是 1.31 steps/min，B3 是 1.23 steps/min，B5 是 1.32 steps/min；P2 的整體精度值是 1.31 steps/min，未達整體精度門檻 1.20 steps/min。P2 對 B3 的差距只有 0.08 steps/min，配對結果是 0 wins、10 ties、1 losses，CI 也重疊。重點不是誰奪冠，而是 B3、P2、B5 幾乎打平，個體差異更大。

**邊界句：** 不能說 B3 顯著較好。

### 4. 為什麼不用真實影片？

這是隱私與研究設計的選擇：真實影片、frames、個別 skeleton 都可能重新識別參與者。簡報只用 aggregate 圖表與 synthetic pose 示意，足以說明方法與結果。要看影片才能相信的 claim，我們就不放進主證據。

**邊界句：** 沒有影片不等於沒有驗證，但影片也不是本研究的展示素材。

### 5. Health&Gait 為何不能測 full scheme？

它只釋出 AlphaPose、沒有來源 RGB，所以只能跑單一模型；effective sample size 不足，無法估計。沒有多模型就沒有 fusion、ESS 或 common-mode，不能回答 RQ4 的 full scheme。它最多是 single-model portability appendix，不是 L4。

**邊界句：** 不能把 single-model 結果說成 external transport。

### 6. 這能不能臨床使用？

不行，這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。樣本只有 11 位、單一資料集，checklist 也還沒有前瞻驗證。臨床使用需要場域驗證、同意與監管審查。

**邊界句：** 這不是診斷工具；這個結果不支持臨床決策。我們只能說在這個場域、這個族群、這個 pipeline 下，結果成立。

### 7. common-mode 只有 1 例，還能說什麼？

我們只能說偵測到 1 例 common-mode failure，failure rate 不可估計。這是警告訊號，不是 abstention 有效的證明。下一步要更大的樣本與更多失效案例。

**邊界句：** 不能說我們解決了 common-mode。

### 8. coverage 只有 53%，夠嗎？

不夠；目標是 80%，實際 retained 是 58%（58 clips），primary 是 53%（53 clips）。2 位受試者被排除，所以選擇性輸出門檻與敏感度項目是 not_estimable，不能把 primary MAE 當成完整覆蓋。這是 negative result，也是報告的邊界。

**邊界句：** 低 coverage 下的 MAE 不能外推成高 coverage 的表現。

### 9. 可靠度排序門檻的 CI 跨過門檻，算通過嗎？

點估計是 0.37，可靠度排序門檻是 0.30，gate 狀態是 pass，但 95% CI 是 0.26–0.49，跨過門檻。所以我們說 weak evidence，不說 calibration 或強證據。可靠度能排序誤差，但不保證校準。

**邊界句：** 不能把點估計通過說成確定通過。

### 10. Should 面板降級會怎樣？

canonical layout 需要 Should 面板；缺 panel 時 canonical builder 會 fail closed，不能產生看起來完整的 deck。降級時要刪掉該 panel，或在該主題標 exploratory 並在 limitation 說明；不能把 exploratory 數字當 canonical。這是研究誠信的紅線。

**邊界句：** 降級不是刪掉證據，而是把 claim 縮到資料支持的範圍。

### 11. 數字要怎麼重跑？

每個 canonical run 都有 manifest：git commit、config hash、input SHA256、uv.lock SHA256、run_id 與 output hash。重跑指令在 README 的 Reproduce 區段，deck_numbers.json 是唯一數字來源。clean checkout 加上相同 config，才能重現相同數字。

**邊界句：** 口頭數字或手改結果都不算 canonical。

### 12. 參與者隱私怎麼保護？

participant ID 是 pseudonymous，身份映射在 repo 外；raw video、frames、pose dumps 都不進版控。簡報只用 aggregate 與 synthetic 素材，沒有可識別影像。派生資料也當成敏感資料處理。

**邊界句：** 不能把 participant data 貼進 prompt、issue 或 commit。

### 13. 校準判定 supported_too_wide，算通過嗎？

低目標命中 9 位、寬度 5.49 steps/min，門檻要求至少 9 位 命中且寬度不超過上限，所以判定為 supported_too_wide（校準有效，但區間太寬）。不能說可部署。

**邊界句：** 寬度超過門檻時不能宣稱可部署，只能說校準形式成立。

### 14. 權重探索沒贏，為什麼還要做？

格子 1.29 steps/min、基因演算法 1.39 steps/min，與未加權的差異 -0.05 steps/min，信賴區間含無值，所以沒有證據說加權更好。全樣本表面 231 points 只是描述。

**邊界句：** 負結果也照報：權重探索只作 exploratory secondary，不升為主要結果。

### 15. 預算對齊的基因演算法和格子搜尋比，差多少？

預算對齊的樣本外誤差是 1.28 steps/min，基因演算法是 1.39 steps/min，差異 0.01 steps/min。差異小於事先定的優勢門檻，所以沒有證據說哪個更好。

**邊界句：** 預算調整是設計細節，不改變負結果；仍然只作 exploratory secondary。

### 16. 靈敏度分析的命中和主要分析相同嗎？

主要分析 88 clips 命中 9 位；靈敏度分析 97 clips 命中 9 位。分開報告，不混合。

**邊界句：** 靈敏度結果只作備份檢查，不取代主要分析的判定。

### 17. 依風險分組的結果，能當決策規則嗎？

低風險組覆蓋 80%、高風險組覆蓋 83.3%。這是描述性的分組結果，不是驗證過的規則。

**邊界句：** 不能把風險分組當成臨床決策規則；這不是診斷工具。

## 排練與超時處理

1. 目前狀態：尚未實測；需要報告者人工排練並記錄，工具估算不能代替。
2. 至少排練三次並計時；最後一次錄音或錄影，檢查語速、停頓與轉場。
3. 目標 570–600 秒（9:30–10:00）；超過 10:00 時先砍動機與方法的細節，不砍成果區段的證據。
4. 10 分鐘版本只加解釋與停頓，不新增主題或數字。
5. 實測後以 `uv run python scripts/build_speaker_script.py --rehearsal-seconds <秒數>` 重跑；實測通過才標成 canonical。
