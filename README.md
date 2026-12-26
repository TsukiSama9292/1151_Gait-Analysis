# Gait-Analysis

以影片為輸入的高齡者步態分析研究專案：把步行影片轉成可觀察、可重現的步態測量，並在每個數字旁保留品質、不確定性與適用邊界。

本專案產出的是研究用測量與決策支援，**不是臨床工具**，也不是醫療器材；不提供診斷、跌倒預測或治療建議。期末研究題目為《步頻量測的可信邊界：高齡者影片步頻分析的可重現性、不確定性與校準》，版本 `0.1.0`。

## 研究動機與銀髮族關聯

高齡者的行動能力與步態、步頻密切相關。步頻是每分鐘走幾步，門檻低、容易從影片觀察，是理解行動能力的核心時序量；但影片只拍到二維畫面，姿勢估計、遮擋、攝影機視角、影格率與步態本身的變異都會讓同一個人的步頻估計出現偏差。

因此，本研究不追求選出單一「最準」的姿勢模型，而是回答一個更實際的問題：**這個步頻數字在什麼條件下可信、什麼時候應該停止報告**。所有看起來像臨床指標的數字都必須與限制、品質旗標與不確定性一起出現。

## 從提案到期末階段：Before/After

研究在 2026-11-18 公開提案，2026-12-02 轉向可信度研究，2026-12-05 進入校準與最終報告，2026-12-10 完成校準工作與參考文獻查核。中間的轉向、負面結果與未執行項目都保留在文件和交付物裡。

| 面向 | 提案（2026-11-18） | 期末階段（2026-12-05 進入校準與最終報告） |
|---|---|---|
| 研究問題 | 可靠度加權融合能不能改善步頻？重點是模型排名與平均誤差。 | 這個步頻數字什麼時候可信、什麼時候應該停止報告？重點是可信邊界。 |
| 分析單位 | 先導片段與模型比較，平均誤差容易藏住個體差異。 | 參與者層級分析集；分割在建模前凍結，不讓同一參與者的片段跨組。 |
| 方法主軸 | 模型融合、可靠度加權與平均誤差排名。 | 可靠度限制、共同失效、壓力測試、跨相機外推、參與者層級共形區間與停止報告檢查表。 |
| 主要結論 | 期待融合打敗最佳單一模型。 | 融合沒有打敗最佳單一模型；這是負面結果，不是被隱藏的失敗。 |
| 交付重心 | 舊提案線與舊版報告。 | 22 頁簡報、5 頁純中文論文、990 秒（目標）逐字講稿與可公開閱讀的開源文件。 |

時間線：2026-11-18 公開提案；2026-12-02 文獻回顧與負面結果使研究方向轉向可信度，舊提案線封存；2026-12-05 進入校準與最終報告；2026-12-09 訂定期末報告目標檔名；2026-12-10 完成校準工作與參考文獻查核。期末報告階段沒有執行的項目包括光流補位、臨床關聯分析（後來在延伸研究中做了探索），以及資料集 Health & Gait（公開步態資料集，參與者年齡分布偏年輕）的三模型完整外部驗證；這些缺口都如實寫在限制裡。

## 資料來源與分析集

- **主要資料集：** 公開高齡者步態資料集 TOAGA（Toronto Older Adults Gait Archive，多倫多高齡者步態資料庫），以慣性量測系統 Xsens（穿戴式感測器）作為步頻參考。
- **分析集流程：** 394 個公開姿勢 CSV（逗號分隔值） → 383 個模型—片段輸出（3 個模型各自可計算步頻的序列合計，不是唯一片段數） → 100 個唯一片段 → 88 個具備三個姿勢模型完整輸出的片段 → 11 位有可用 Xsens 參考的參與者。
- **姿勢模型：** 3 個模型，分別是 AlphaPose（開源全身人體姿勢估計工具）、Detectron（Meta 開發的開源電腦視覺模型框架）與 OpenPose（卡內基美隆大學開發的開源二維人體姿勢估計工具）。分析集以參與者為單位，共 11 位；88/100 個片段具備三個模型的完整三元組輸出，比例為 88%（這是片段層級的完整度，不是參與者比例）。
- **相機限制：** 攝影機視角為上方／下方雙相機（top/bottom），上下相機沒有同步，因此不做事件層級或跨視角一致性宣稱。主要精度結果是參與者層級的整體摘要；攝影機視角與行走方向的分層只是次要描述（`analysis_role=secondary_descriptive`），不是主要結果，也不是跨相機外推或外部驗證。
- **外部資料集邊界：** 公開資料集 Health & Gait 只釋出單一姿勢模型 AlphaPose 的結果，沒有原始彩色影像，也沒有 Detectron 與 OpenPose 輸出；它只能作單模型可攜性提醒，**不是外部驗證**，也不能用來驗證融合或共同失效。

## 主要結果

測量與評估結果的數字共用 `results/deck_numbers.json`（JSON 文字資料檔）這個唯一數值來源；簡報、論文與講稿都透過同一個渲染介面取值，不手動輸入。資料集流程的 394 與 383 不在這個數值來源中，分別取自 `results/pipeline_parity.json` 的 `dataset.n_pose_files` 與 `warnings.pilot_clip_rows`，並由測試核對。

**測量範圍與缺值。** 影片影格率為 30.00 影格／秒；攝影機視角為上方／下方雙相機，上下相機沒有同步；輸入姿勢是二維影像關節點座標，但步頻是最終的時序量，因此結果的座標框架與校準狀態皆為不適用（`not_applicable`）。100 個片段中有 88 個完整三元組，另有 12 個片段缺至少一個模型輸出；這個缺值覆蓋與品質邊界和結果一起報告。

**精度與模型比較。** 11 位高齡者、100 個片段中，有 88 個片段具備 3 個姿勢模型的完整輸出。參與者層級平均絕對誤差：Detectron 1.23 步／分鐘（95% 信賴區間 0.68 步／分鐘–1.83 步／分鐘）、本研究方法 1.31 步／分鐘（95% 信賴區間 0.81 步／分鐘–1.88 步／分鐘）、三模型中位數 1.32 步／分鐘（95% 信賴區間 0.71 步／分鐘–2.06 步／分鐘）；AlphaPose 1.78 步／分鐘（95% 信賴區間 1.06 步／分鐘–2.55 步／分鐘）、OpenPose 9.93 步／分鐘（95% 信賴區間 4.03 步／分鐘–16.66 步／分鐘）。本研究方法的單一參與者最差誤差為 2.96 步／分鐘。Detectron 與本研究方法只差 0.08 步／分鐘，配對結果是本研究方法對 Detectron 為 0 勝、10 平、1 負；事先設定的整體精度門檻是 1.20 步／分鐘，沒有達標。前幾名差距小於個體差異，所以我們不宣稱哪個模型顯著較好。

**可靠度與選擇性輸出。** 可靠度分數與絕對誤差的整體排序相關係數為 0.37，95% 信賴區間 0.26–0.49；點估計高於預設門檻 0.30，但區間跨過門檻，因此只算弱證據，不宣稱穩定達標。同一位參與者內的相關為 0.61（信賴區間 0.40–0.73），比整體高，但仍不是校準。低不確定度組的誤差中位數仍有 1.91 步／分鐘，所以「信心高」不等於「答案對」。選擇性輸出的目標覆蓋率是 80%，實際覆蓋率為 58%（58 個片段），主要分析覆蓋率只有 53%（53 個片段），選擇性門檻無法估計；共同失效只觀察到 1 例。

**壓力測試與跨相機外推。** 35 個條件中，有 12 個條件的第一名改變；本研究方法的誤差範圍是 0.98 步／分鐘–4.99 步／分鐘。跨相機外推整體不被支持（狀態 `not_supported`）：第一項檢查不被支持，排序相關係數是 -0.04（信賴區間 -0.20–0.15），低於預設門檻 0.30；檢查二無法估計（狀態 `not_estimable`，覆蓋比例 62.5%，目標 80%）。具完整覆蓋的最短視窗是 4.00 秒，但最差模型誤差達 33.06 步／分鐘；因此沒有找到安全可用的短視窗，視窗越短，能說的邊界越窄。

**不確定性區間。** 區間以 Detectron 的步頻估計建立，不是本研究方法。80% 共形區間在 11 位中命中 9 位，覆蓋率 81.8%（95% 信賴區間 48.2%–97.7%），平均寬度 5.49 步／分鐘，超過事先設定的上限 5.00 步／分鐘，判定為「校準有效但區間太寬」；90% 區間在 11 位中命中 10 位，覆蓋率 90.9%（95% 信賴區間 58.7%–99.8%），平均寬度 5.91 步／分鐘。命中達標與寬度上限分開判定，不把「有區間」說成「區間夠窄」。

**權重探索。** 固定權重、格子搜尋與基因演算法都是負面結果：格子搜尋的樣本外誤差是 1.29 步／分鐘、基因演算法是 1.39 步／分鐘；Detectron 的誤差減去加權方法是 -0.05 步／分鐘（負值代表加權方法誤差較大），信賴區間 -0.33 步／分鐘至 0.17 步／分鐘，包含零。權重探索只作探索性次要分析，不提升為主要主張。

## 延伸研究：影片變差時的步頻量測（2026-12-24 起）

期末報告之後的研究，主軸改為影像處理：影片有雜訊、太暗或模糊時，步頻會錯多少；先修復影片有沒有用；能不能用不靠關節點的光流，抓出量錯的步頻。四項成功標準在看到結果之前就已凍結，沒達標也照實寫出。

- **光流量原始影片：取決於怎麼看被拒絕的走路。** 量得出來的走路誤差達標，但把量不出來的也算成嚴重錯誤就不達標。
- **網路的動作目標（一般影片）：依規則達標，但效果很小。** 換另一種光流評分方向相反，所以不宣稱動作目標確實有效。
- **自有網路讓步頻更準（走路影片）：沒有達標。** 自有網路比不修復準，但沒有證實勝過傳統方法，加入動作目標也沒有讓步頻更準；換一組隨機種子再量重度劣化，結論相同。
- **光流抓出嚴重錯誤：沒有達標。** 影片變差時光流常量不出步頻，抓到的錯誤比多跑一個骨架模型少。

論文稿件在 `docs/research-paper/paper.md`，重跑步驟、資料來源與限制在 `docs/image-robust-cadence.md`，規格與工單在 `.scratch/image-robust-cadence/`。

## 限制與研究定位

- **樣本與外部效度：** 只有 11 位高齡者、單一公開資料集；參與者層級分析讓有效樣本數更小。沒有外部多模型資料集，所以不能說完成外部驗證；跨相機只換視角，不是換場域或換族群。
- **資料缺口：** Health & Gait 只有單一模型，不能用來驗證融合或共同失效；光流補位與臨床關聯分析在期末報告階段沒有執行；延伸研究只做了探索，沒有證實有用。
- **臨床邊界：** 所有結果只作測量與決策支援，**不是診斷**，也不是跌倒預測或治療建議；資料不足或品質旗標不通過時，停下來比補數字重要。
- **研究定位：** 姿勢模型的信心分數、跨模型比較與不確定性量化，在影像步態研究中已被使用；本研究不主張這些概念由我們提出。我們的差異是把信心分數、跨模型離散度、缺值率與步態週期性特徵組合成可預測步頻誤差的訊號，再用共形預測建立可信邊界與停止報告條件，並把負面結果與跨相機外推放在同一個評估框架裡。

## 交付物

| 交付物 | 內容與檔名 | 可追溯來源 |
|---|---|---|
| 20 分鐘期末簡報 | 22 頁：20 頁主簡報＋2 頁備用。輸出檔名為 `results/deck/期末報告_20分鐘_YYYY-MM-DD.pptx`（PPTX 格式簡報檔）與同名 PDF（可攜式文件格式）；二進位不進版控。 | `results/deck_numbers.json`、`results/visual_assets.json`、`results/speaker_script.json`；manifest（產出清單）為 `results/deck_manifest.json`。 |
| 5 頁純中文研討會論文 | A4（紙張尺寸）、單欄、12pt、3 圖＋2 表。輸出檔名為 `results/paper/成果報告書_YYYY-MM-DD.docx`（DOCX 格式 Word 文件檔）與同名 PDF（二進位不進版控）。 | `results/deck_numbers.json`、`results/visual_assets.json`；manifest 為 `results/paper_manifest.json`。 |
| 完整逐字講稿與問答 | 22 頁逐字稿；正文配時目標 990 秒（16 分 30 秒），目前是依字數估算的目標值，尚未人工試講（`artifact_role=draft`、`rehearsal.status=pending_human`、實測秒數為空）；總報告上限 1200 秒，保留 210 秒插問與切換緩衝。備用頁講稿另標示「只在被問到時使用」。 | `docs/speaker-script.md`、`docs/qa.md`、`results/speaker_script.json`；人工試講後以 `uv run gait speaker-script --rehearsal-seconds <秒>` 記錄實測秒數。 |
| 視覺與參考文獻 | 共用圖表、替代文字與 26 條 IEEE（電機電子工程師學會）格式書目（期末簡報列前 12 條核心文獻，論文使用前 13 條）。 | `results/visual_assets.json`、`src/gait_analysis/bibliography.py`、`docs/references-verification.md`。 |
| 開源與資料治理文件 | MIT（寬鬆開源授權）條款、`CITATION.cff`（引用資訊檔）、貢獻指南與資料使用聲明。 | `LICENSE`、`CITATION.cff`、`CONTRIBUTING.md`、`DATA_USE.md`。 |

舊的 25 頁版本來自改寫前的舊版 `src/gait_analysis/deck.py`，只存在於 git 歷史，不再維護，也不是 canonical 交付物。`.scratch/archive/proposal-rewrite/wip/docs/proposal-2026-11-18/build_final_deck.py` 封存的是 2026-12-02 的 20 頁產生器，同樣已經停止維護，不是現行 canonical。現行 canonical 期末簡報是這份 22 頁、20 分鐘版本。

## 重建方式

環境使用 Python 3.12 與 `uv`；`pyproject.toml` 與 `uv.lock` 是唯一的依賴來源。先同步環境並跑品質檢查：

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest                  # 沒有影像套件時，影像測試會略過
uv run --group vision pytest   # 完整測試，含影像階段（提交檢查使用）
node scripts/check-tracked-secrets.cjs
```

完整 canonical 主鏈可從單一入口執行，依序重建上游分析、報告資料、視覺、講稿、簡報與論文；論文使用同一份 canonical 報告與視覺資料。canonical 啟動時要求工作樹乾淨，整條主鏈會把本鏈自身的產出視為同一次執行，因此各步驟 manifest 可維持 `git_dirty=false`。任何一步失敗就停止，該步會清除自己的半成品、輸出與舊 manifest（失敗步驟之前已完成的輸出會保留，需從失敗步驟重新執行）。所有輸出與 manifest 以原子方式寫入，manifest 記錄程式版本、設定、輸入與輸出 sha256（檔案雜湊值）、`git_dirty` 與執行編號；正式 canonical 發布要求 `git_dirty` 為 false，髒工作樹會拒絕發布（本機重現可加 `--allow-dirty`，但 manifest 仍會如實記錄）：

```bash
uv run gait canonical --toaga-root <path> --pilot-results <path> --pose-root <path>

# 僅本機重現、允許髒工作樹：
uv run gait canonical --toaga-root <path> --pilot-results <path> --pose-root <path> --allow-dirty
```

若不重跑上游分析，只從已提交的 canonical 結果重建報告與交付物，依賴順序為：

```bash
uv run gait report
uv run gait visuals
uv run gait speaker-script
uv run gait deck
uv run gait paper
```

各產生器都會先驗證來源 manifest 與雜湊，再原子替換輸出與 manifest，並要求工作樹乾淨。若同一次 canonical 主鏈先前步驟已改寫受版控輸出，可用可重複的 `--ignore-dirty-path` 將主鏈已宣告的輸出路徑列入忽略；原始碼、未宣告路徑與其他變更仍會被拒絕，實際忽略的清單也會記錄在 manifest 與視覺登記冊。因此以個別子命令逐步重建、未使用主鏈忽略清單時，每一步產生受版控的新輸出與 manifest 後，必須先提交，再執行下一步；`gait canonical` 會在一次執行內把整條主鏈的產出視為自身輸出，仍要求啟動前工作樹乾淨。若只在本機重現而尚未逐步提交，可對子命令加上 `--allow-dirty`，但 manifest 會如實記錄 `git_dirty=true`，不可當成正式 canonical 發布。若已有人工試講實測秒數，可在 `gait canonical` 或 `gait speaker-script` 加上 `--rehearsal-seconds <秒>` 記錄；未提供時講稿維持待人工試講。`gait deck` 與 `gait paper` 分別產生 22 頁簡報與 5 頁論文，並拒絕缺漏、過期或髒工作樹的來源。簡報、論文與講稿的測試會檢查 manifest 是否指向同一份 `results/deck_numbers.json` run 與相同雜湊。外部傳輸協定與 Health & Gait 單模型附錄不在 canonical 主鏈中，需各自以 `uv run gait external-transport` 與 `uv run gait health-gait` 執行；兩者都不是外部驗證。完整指令說明見 `uv run gait --help` 與 `uv run gait <command> --help`。

## 資料與隱私邊界

完整資料治理規範與同意、撤回、保留期限細節見 `DATA_USE.md`；以下是公開交付物的重點：

- **非臨床用途：** 本專案不是臨床工具；所有輸出僅供研究、測量與決策支援，不得用於診斷、跌倒預測或治療建議，也不是外部驗證。
- **參與者資料與既有例外：** 除本節所列既有凍結去識別衍生 CSV 例外外，不得重新散布參與者資料。原始影片、影格、姿勢原始檔、嵌入向量與可辨識衍生資料都不進版控，`data/` 除 `data/README.md` 外全部由 `.gitignore` 排除；公開展示與交付物只使用彙總數字、manifest、文字來源與合成或去識別示意圖。既有版本控制中保留少數去識別、匿名的參與者層級與片段層級衍生 CSV（包含排除清單與片段清單，例如 `results/health_gait_appendix.participant_speed.csv`，以及 `.scratch/archive/proposal-rewrite/wip/results/` 與 `docs/proposal-2026-11-18/pilot/results/` 下的凍結表格），作為公開資料集 TOAGA 與 Health & Gait 的重現證據，仍受各自原始資料集授權約束；其中沒有原始影片、影格、影像、原始骨架或直接識別資訊，也不新增同類檔案。
- **匿名與保留期限：** 參與者使用匿名編號；身分對照表留在受控環境、不進倉庫；每段錄影都必須有同意或倫理審查參考與允許用途範圍，依核准的保留期限保存，逾期刪除或匿名化，並依政策處理參與者撤回。再識別風險與敏感資料細節見 `DATA_USE.md`。
- **外部資料集與第三方內容：** TOAGA、Health & Gait 等外部資料集各自受其授權條款與使用條款約束，不因本專案的 MIT（寬鬆開源授權）而改變；第三方技能（skill）目錄（frontend-design、pptx、frontend-slides、huashu-design）只放在本地參考、不進版控、不重新授權，各依其原始授權條款；專案自有的技能文件仍採本專案的 MIT 授權。引用或再利用前請查閱原始授權。
- **機密資訊：** 不得提交 `.env`、憑證、權杖或私鑰；提交前執行 `node scripts/check-tracked-secrets.cjs`。開發與貢獻規則見 `CONTRIBUTING.md`。

## 開源與引用

本專案原創程式碼與文件採 MIT 授權，著作權人為「2026 Gait-Analysis contributors」，完整條文見 `LICENSE`。引用資訊見 `CITATION.cff`，其題目與 README、論文題目一致，版本（`0.1.0`）與 `pyproject.toml`、README 一致（論文內文不列版本）；作者姓名與單位欄位在倉庫中保留占位符，繳交前只在實際提交文件填入正確資訊，不把個資寫進版控。參與方式、開發環境、品質檢查與分支／Pull Request（拉取請求）流程見 `CONTRIBUTING.md`；資料使用邊界見 `DATA_USE.md`。本次只完成最低限度的公開閱讀與合法使用整備，沒有建立 CI（持續整合）、Issue（問題單）模板、release（發布）或部署流程。

## 參考文獻

所有人類可讀交付物共用同一份 IEEE 格式書目（共 26 條，來源為 `src/gait_analysis/bibliography.py`）。期末簡報列前 12 條核心文獻，論文使用前 13 條，以下列出 README 的完整 26 條清單；識別碼核對紀錄見 `docs/references-verification.md`。

[1] S. Mehdizadeh, H. Nabavi, A. Sabo, T. Arora, A. Iaboni, and B. Taati, "Concurrent validity of human pose tracking in video for measuring gait parameters in older adults: a preliminary analysis with multiple trackers, viewing angles, and walking directions," Journal of NeuroEngineering and Rehabilitation, vol. 18, no. 1, Art. no. 139, 2021, doi: 10.1186/s12984-021-00933-0.
[2] S. Mehdizadeh, H. Nabavi, A. Sabo, T. Arora, A. Iaboni, and B. Taati, "The Toronto Older Adults Gait Archive: video and 3D inertial motion capture data of older adults' walking," Scientific Data, vol. 9, no. 1, Art. no. 398, 2022, doi: 10.1038/s41597-022-01495-z.
[3] K.-D. Ng, S. Mehdizadeh, A. Iaboni, A. Mansfield, A. J. Flint, and B. Taati, "Measuring gait variables using computer vision to assess mobility and fall risk in older adults with dementia," IEEE Journal of Translational Engineering in Health and Medicine, vol. 8, Art. no. 2100609, 2020, doi: 10.1109/JTEHM.2020.2998326.
[4] Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei, and Y. Sheikh, "OpenPose: realtime multi-person 2D pose estimation using part affinity fields," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 43, no. 1, pp. 172–186, 2021, doi: 10.1109/TPAMI.2019.2929257.
[5] K. Iskakov, E. Burkov, V. Lempitsky, and Y. Malkov, "Learnable triangulation of human pose," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 7717–7726, doi: 10.1109/ICCV.2019.00781.
[6] D. Regev and E. B. Bamani, "Confidence filtering in video-based gait assessment: measurement error versus selection shift," arXiv:2610.39704, 2026. [Online]. Available: https://arxiv.org/abs/2610.39704.
[7] S. Donahue, I. Djuraskovic, K. Shah, F. Sinz, R. Chafetz, and R. J. Cotton, "EMBC Special Issue: Calibrated uncertainty for trustworthy clinical gait analysis using probabilistic multiview markerless motion capture," IEEE Transactions on Biomedical Engineering, vol. 73, no. 8, pp. 2889–2898, 2026, doi: 10.1109/TBME.2026.3691128.
[8] R. J. Cotton and F. H. Sinz, "Biomechanical reconstruction with confidence intervals from multiview markerless motion capture," in Proc. Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC), 2025, pp. 1–7, doi: 10.1109/EMBC58623.2025.11253412.
[9] C. D. Pace, A. M. De Nunzio, C. De Stefano, F. Fontanella, and M. Molinara, "Uncertainty-aware mapping from 3D keypoints to anatomical landmarks for markerless biomechanics," arXiv:2603.26844, 2026. [Online]. Available: https://arxiv.org/abs/2603.26844.
[10] Z. Li, Z. Li, J. Gao, and Y. Gao, "Boundary-aware uncertainty-calibrated markerless multiview lower-limb pose-to-quality modeling for sports technique assessment," Image and Vision Computing, vol. 178, Art. no. 106324, 2027, doi: 10.1016/j.imavis.2026.106324.
[11] Y. Geifman and R. El-Yaniv, "SelectiveNet: a deep neural network with an integrated reject option," in Proc. 36th Int. Conf. Mach. Learn. (ICML), vol. 97, 2019, pp. 2151–2159. [Online]. Available: https://proceedings.mlr.press/v97/geifman19a.html.
[12] A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," arXiv:2107.07511, 2021. [Online]. Available: https://arxiv.org/abs/2107.07511.
[13] J. Zafra-Palma, N. Marín-Jiménez, J. Castro-Piñero, M. Cuenca-García, R. Muñoz-Salinas, and M. J. Marín-Jiménez, "Health & Gait: a dataset for gait-based analysis," Scientific Data, vol. 12, no. 1, Art. no. 44, 2025, doi: 10.1038/s41597-024-04327-4.
[14] H.-S. Fang, J. Li, H. Tang, C. Xu, H. Zhu, Y. Xiu, Y.-L. Li, and C. Lu, "AlphaPose: whole-body regional multi-person pose estimation and tracking in real time," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 6, pp. 7157–7173, 2023, doi: 10.1109/TPAMI.2022.3222784.
[15] J. Stenum, C. Rossi, and R. T. Roemmich, "Two-dimensional video-based analysis of human gait using pose estimation," PLOS Computational Biology, vol. 17, no. 4, Art. no. e1008935, 2021, doi: 10.1371/journal.pcbi.1008935.
[16] Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, and R. Girshick, "Detectron2," 2019. [Online]. Available: https://github.com/facebookresearch/detectron2.
[17] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4878–4887, arXiv:1705.08500. [Online]. Available: https://arxiv.org/abs/1705.08500.
[18] V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World. New York, NY, USA: Springer, 2005, doi: 10.1007/b106715.
[19] R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, "Predictive inference with the jackknife+," Annals of Statistics, vol. 49, no. 1, pp. 486–507, 2021, doi: 10.1214/20-AOS1965.
[20] C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," Biometrika, vol. 26, no. 4, pp. 404–413, 1934, doi: 10.1093/biomet/26.4.404.
[21] J. M. Bland and D. G. Altman, "Statistical methods for assessing agreement between two methods of clinical measurement," The Lancet, vol. 327, no. 8476, pp. 307–310, 1986, doi: 10.1016/S0140-6736(86)90837-8.
[22] G. S. Collins, J. B. Reitsma, D. G. Altman, and K. G. M. Moons, "Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement," BMJ, vol. 350, Art. no. g7594, 2015, doi: 10.1136/bmj.g7594.
[23] E. W. Steyerberg and Y. Vergouwe, "Towards better clinical prediction models: seven steps for development and an ABCD for validation," European Heart Journal, vol. 35, no. 29, pp. 1925–1931, 2014, doi: 10.1093/eurheartj/ehu207.
[24] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall/CRC, 1993, doi: 10.1007/978-1-4899-4541-9.
[25] R. Caruana, A. Niculescu-Mizil, G. Crew, and A. Ksikes, "Ensemble selection from libraries of models," in Proc. 21st Int. Conf. Mach. Learn. (ICML), 2004, p. 18, doi: 10.1145/1015330.1015432.
[26] J. H. Holland, Adaptation in Natural and Artificial Systems. Ann Arbor, MI, USA: University of Michigan Press, 1975. [Online]. Available: https://openlibrary.org/books/OL5070129M.
