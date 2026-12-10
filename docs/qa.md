# 口試 Q&A 準備

- 來源：`results/speaker_script.json`；report run_id `20261210T043844950873Z-ec1eadcb-b4bcc5`。
- 每題以 2–4 句回答，另附邊界句；數字全部來自 `deck_numbers.json`。

## 1. 為什麼只有 11 位？

TOAGA 釋出的參與者比可分析母體多，但只有 11 位 有 Xsens reference，完整三元組是 88 clips／100 clips。這是可分析母體，不是我們挑掉的結果。小樣本讓 CI 變寬，所以我們把個體與不確定性一起報。

**邊界句：** 不能說這 11 位代表所有高齡者。

## 2. cross-camera transport 為何不是 external validation？

它只換相機視角，資料集、reference、protocol 都相同；participant 是 disjoint，但場域沒有換。整體結果是 not_supported：T1 not_supported，rho -0.04；T2 not_estimable，coverage 62.5%，低於目標 80%。external validation 需要新的資料集、新的場域與獨立 reference。

**邊界句：** 我們只能說在 TOAGA 內，相機視角 transport 未獲支持。

## 3. P2 為何沒有贏？

P2 的 MAE 是 1.31 steps/min，B3 是 1.23 steps/min，B5 是 1.32 steps/min；P2 的整體精度值是 1.31 steps/min，未達整體精度門檻 1.20 steps/min。P2 對 B3 的差距只有 0.08 steps/min，配對結果是 0 wins、10 ties、1 losses，CI 也重疊。重點不是誰奪冠，而是 B3、P2、B5 幾乎打平，個體差異更大。

**邊界句：** 不能說 B3 顯著較好。

## 4. 為什麼不用真實影片？

這是隱私與研究設計的選擇：真實影片、frames、個別 skeleton 都可能重新識別參與者。簡報只用 aggregate 圖表與 synthetic pose 示意，足以說明方法與結果。要看影片才能相信的 claim，我們就不放進主證據。

**邊界句：** 沒有影片不等於沒有驗證，但影片也不是本研究的展示素材。

## 5. Health&Gait 為何不能測 full scheme？

它只釋出 AlphaPose、沒有來源 RGB，所以只能跑單一模型；effective sample size 不足，無法估計。沒有多模型就沒有 fusion、ESS 或 common-mode，不能回答 RQ4 的 full scheme。它最多是 single-model portability appendix，不是 L4。

**邊界句：** 不能把 single-model 結果說成 external transport。

## 6. 這能不能臨床使用？

不行，這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。樣本只有 11 位、單一資料集，checklist 也還沒有前瞻驗證。臨床使用需要場域驗證、同意與監管審查。

**邊界句：** 這不是診斷工具；這個結果不支持臨床決策。我們只能說在這個場域、這個族群、這個 pipeline 下，結果成立。

## 7. common-mode 只有 1 例，還能說什麼？

我們只能說偵測到 1 例 common-mode failure，failure rate 不可估計。這是警告訊號，不是 abstention 有效的證明。下一步要更大的樣本與更多失效案例。

**邊界句：** 不能說我們解決了 common-mode。

## 8. coverage 只有 53%，夠嗎？

不夠；目標是 80%，實際 retained 是 58%（58 clips），primary 是 53%（53 clips）。2 位受試者被排除，所以選擇性輸出門檻與敏感度項目是 not_estimable，不能把 primary MAE 當成完整覆蓋。這是 negative result，也是報告的邊界。

**邊界句：** 低 coverage 下的 MAE 不能外推成高 coverage 的表現。

## 9. 可靠度排序門檻的 CI 跨過門檻，算通過嗎？

點估計是 0.37，可靠度排序門檻是 0.30，gate 狀態是 pass，但 95% CI 是 0.26–0.49，跨過門檻。所以我們說 weak evidence，不說 calibration 或強證據。可靠度能排序誤差，但不保證校準。

**邊界句：** 不能把點估計通過說成確定通過。

## 10. Should 面板降級會怎樣？

canonical layout 需要 Should 面板；缺 panel 時 canonical builder 會 fail closed，不能產生看起來完整的 deck。降級時要刪掉該 panel，或在該主題標 exploratory 並在 limitation 說明；不能把 exploratory 數字當 canonical。這是研究誠信的紅線。

**邊界句：** 降級不是刪掉證據，而是把 claim 縮到資料支持的範圍。

## 11. 數字要怎麼重跑？

每個 canonical run 都有 manifest：git commit、config hash、input SHA256、uv.lock SHA256、run_id 與 output hash。重跑指令在 README 的 Reproduce 區段，deck_numbers.json 是唯一數字來源。clean checkout 加上相同 config，才能重現相同數字。

**邊界句：** 口頭數字或手改結果都不算 canonical。

## 12. 參與者隱私怎麼保護？

participant ID 是 pseudonymous，身份映射在 repo 外；raw video、frames、pose dumps 都不進版控。簡報只用 aggregate 與 synthetic 素材，沒有可識別影像。派生資料也當成敏感資料處理。

**邊界句：** 不能把 participant data 貼進 prompt、issue 或 commit。

## 13. 校準判定 supported_too_wide，算通過嗎？

低目標命中 9 位、寬度 5.49 steps/min，門檻要求至少 9 位 命中且寬度不超過上限，所以判定為 supported_too_wide（校準有效，但區間太寬）。不能說可部署。

**邊界句：** 寬度超過門檻時不能宣稱可部署，只能說校準形式成立。

## 14. 權重探索沒贏，為什麼還要做？

格子 1.29 steps/min、基因演算法 1.39 steps/min，與未加權的差異 -0.05 steps/min，信賴區間含無值，所以沒有證據說加權更好。全樣本表面 231 points 只是描述。

**邊界句：** 負結果也照報：權重探索只作 exploratory secondary，不升為主要結果。

## 15. 預算對齊的基因演算法和格子搜尋比，差多少？

預算對齊的樣本外誤差是 1.28 steps/min，基因演算法是 1.39 steps/min，差異 0.01 steps/min。差異小於事先定的優勢門檻，所以沒有證據說哪個更好。

**邊界句：** 預算調整是設計細節，不改變負結果；仍然只作 exploratory secondary。

## 16. 靈敏度分析的命中和主要分析相同嗎？

主要分析 88 clips 命中 9 位；靈敏度分析 97 clips 命中 9 位。分開報告，不混合。

**邊界句：** 靈敏度結果只作備份檢查，不取代主要分析的判定。

## 17. 依風險分組的結果，能當決策規則嗎？

低風險組覆蓋 80%、高風險組覆蓋 83.3%。這是描述性的分組結果，不是驗證過的規則。

**邊界句：** 不能把風險分組當成臨床決策規則；這不是診斷工具。

## 固定邊界句

- 「這不是診斷工具。」
- 「這個結果不支持臨床決策。」
- 「我們只能說在這個場域、這個族群、這個 pipeline 下，結果成立。」

## 使用原則

- 先回答問題，再給一個數字，最後收在邊界句；不要展開新主題。
- 被問到資料外推、臨床使用或隱私時，直接使用預先寫好的邊界句。
- 若問題超出 `deck_numbers.json` 的範圍，說明不在本次分析內，不臨時補數字。
