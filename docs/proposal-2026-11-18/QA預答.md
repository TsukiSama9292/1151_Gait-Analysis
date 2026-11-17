# Q&A 預答

**用途：** 2026-11-18 提案報告的問答應對。  
**原則：** 先給結論，再給一個數字，最後說邊界；一題控制在 30–45 秒。  
**範圍：** 21 題，涵蓋研究設計、統計、方法、資料與臨床。答案裡的數字都以 `pilot/results/deck_numbers.json` 與 `extra_numbers.json` 為準。

> 回答模板：**「簡短答案是⋯⋯。我們在 pilot 看到⋯⋯。正式實驗會用⋯⋯檢驗；如果失敗，我們會⋯⋯。」**  
> 不確定的問題，不要硬答；說「這個我們沒有做，會後查證」，比編一個數字安全。

---

## A. 研究設計與終點

### Q1. 為什麼主要終點是 cadence，不是步長、步速或 3D 關節角？

**一句話：** cadence 是唯一同時滿足「不需要相機校正、pose 與 Xsens 都量得到、有臨床意義」的聚合指標。

**展開：**

- 步長、步寬需要像素到公尺的校正，或受試者身高；TOAGA 沒有提供我們可用的相機校正，所以空間量不在 primary 範圍。
- 3D 關節角需要同步多視角或 calibrated 3D；TOAGA 的 top/bottom 沒有同步，不能拿來宣稱 frame-level 3D 真值。
- cadence 是步態速度與節律的複合指標，對透視與距離較不敏感；它也是衰弱、行動能力文獻裡常用的臨床摘要。
- 每位受試者取 clip 中位數，避免單一 outlier clip 把平均值拉走；mean 會作為 sensitivity 描述。
- 代價是 cadence 很粗，看不到節律結構；所以 H2 用 step-time interval 的分布（median、IQR）補這一塊。

**不要說：** 「cadence 一定比步長準」——只能說它在這個資料集與問題裡最可比較。

---

### Q2. 只有 11 位有 Xsens，這樣夠嗎？統計不是會很不穩？

**一句話：** 這是 feasibility study，不是 confirmatory trial；11 位是 TOAGA 的可用上限，我們用 paired design、LOSO 與 subject-level bootstrap 報告不確定性，不把 p 值當唯一結論。

**展開：**

- 統計單位是受試者（n=11），不是 383 段 clip；同一受試者的 clip 高度相關，不能當獨立樣本。
- 11 位對於很大的效果（pilot 的 MAE 差距約 10 步／分）仍可能分得開；對於 1–2 步／分的小差距，CI 會很寬，我們會如實說「不確定」。
- 所有推論用 paired Wilcoxon、10,000 次 subject-level bootstrap、leave-one-subject-out；不做次組宣稱，也不做事後 power。
- 如果 CI 寬到無法區分 P2 與 B3，結論會是「未證實」，不是「有效」。

**不要說：** 「383 段樣本很大」——有效樣本是 14 位／11 位。

---

### Q3. 相機和 Xsens 沒有同步，H2 到底在評什麼？

**一句話：** H2 不做 event-by-event 配對，只在受試者層級比較 step-time 分布的 median 與 IQR。

**展開：**

- 對每位受試者，從 pose 事件算 step-time 的 median 與 IQR；從 Xsens BVH 的踝高度極小值算同樣的分布。
- 因為沒有同步，我們不聲稱「第 k 步對第 k 步」；只問 P3 是否讓分布更接近 Xsens。
- 次要檢查是 within-camera：P3 事件 vs 高信心 pose 事件；這只能說「補位有沒有把事件拉回合理位置」，不是真值驗證。
- H2 是 secondary／exploratory；若沒有達到 20%，我們會降級 P3，不影響 H1。

**不要說：** 「我們會逐步對齊 Xsens」——沒有同步，做不到。

---

### Q4. 用跨模型共識當訓練標籤，不是循環論證嗎？

**一句話：** 共識只用來訓練，Xsens 只用來評估；H1b 就是打破循環的測試。

**展開：**

- 訓練標籤是 `d = |c_m − median(其他模型)|`，不需要 Xsens；它是一個 weak label，不是真值。
- 評估用 Xsens 的 subject-level cadence，且 Xsens 不進訓練、不參與調參。
- H1b 直接問：學到的 reliability 能不能預測 `|c_m − Xsens|`（Xsens 是 subject-level 參考）？如果只能預測共識偏離、不能預測 Xsens 誤差，就代表共識標籤沒有外部效度。
- 若 H1b 失敗，我們會把它寫成 negative result，而不是換一個指標繼續說成功。

**不要說：** 「共識就是真值」——共識只是代理，可能一起錯。

---

### Q5. 如果三個模型一起錯（common-mode bias），你的共識和融合不就一起錯？

**一句話：** 會，這是這個設計最大的弱點；所以我們加 Xsens 外部檢查、運動學先驗、光流與 abstain，而不是宣稱 fusion 可以修正共同偏誤。

**展開：**

- median3 只能處理「三個模型不一致」；如果三個一起高估，median 也會高估。這是明確的 scope limit。
- Xsens 只用於外部驗證，不進訓練，所以它能抓到「共識很自信但全錯」的情況。
- 運動學校驗（步時間 0.5–2.5 s、cadence 48–240、左右差 <20%、ACF ≥0.20）提供不依賴模型一致性的第二條防線。
- 光流只在低可靠度窗口補事件時間，提供第三個訊號；但它沒有絕對尺度，不能修正 cadence 的 common bias。
- 若所有模型的預測誤差都高，系統退回 median3 + quality flag，不給單一數字。

**不要說：** 「我們的方法對 common-mode bias 穩健」——只能說我們有偵測與 abstain 機制。

---

## B. 統計與基線

### Q6. 這跟一般的 ensemble / stacking 有什麼不同？

**一句話：** 一般 ensemble 平均輸出；我們先估計「每個模型這一次錯多少」，再決定怎麼融合，而且把 abstain 當成合法輸出。

**展開：**

- 標準 ensemble 常假設誤差獨立，用固定權重、投票或 confidence 加權；我們的 pilot 顯示 confidence 尺度不同，不能直接加權。
- 我們的特徵包含跨模型離散度、ACF、缺值率、運動學 penalty；目標是預測誤差，不是預測 cadence。
- 融合用 weighted median，並在全部不可靠時退回 median3 + flag；這是一個 decision rule，不是單純的平均。
- B3（median3, MAE 1.41）就是最強的簡單 ensemble baseline；P2 必須在 LOSO 打敗它。如果只贏 B0/B1、輸給 B3，我們不會說 fusion 成功。

**不要說：** 「這是全新的 ensemble」——它是 reliability-aware fusion，borrow 了 ensemble 與 stacking 的概念。

---

### Q7. 為什麼用 weighted median，而不是 weighted mean 或 median3？

**一句話：** 因為 OpenPose 的錯誤是系統性高估，weighted mean 會被它拉走；weighted median 對少數極端值穩健。

**展開：**

- Pilot 的融合天花板：mean3 MAE 4.44、median3 1.41、oracle 0.89。mean 被 OpenPose 拉走，median 比較穩。
- weighted median 在三個模型時，只要兩個模型接近，第三個極端值不會把中心拉走；weighted mean 會。
- 代價是 weighted median 只會選輸入值之一，不會產生新的中間值；所以我們另外輸出區間與 quality flag。
- weighted mean 會作為 sensitivity 分析報告，不會藏起來。

**不要說：** 「weighted median 一定比 weighted mean 好」——只能說在這個誤差結構下更穩健。

---

### Q8. H1 的 3.0 與 1.5 門檻怎麼來的？為什麼不是 1.0 或 5.0？

**一句話：** 3.0 是臨床可接受的絕對上限；1.5 是「不劣於最佳單模型」的相對門檻（0.9 + 0.6）；0.6 是預先設定的設計邊界，不是既有 MCID。

**展開：**

- 3.0 步／分大約是 100 步／分的 3%，是我們願意稱「可用」的上限；它不是從某個正式 MCID 推出來的。
- Pilot 最佳單模型 MAE 0.9；加上 0.6 的非劣性邊界，得到約 1.5。0.6 約為最佳單模型 MAE 的 2/3。
- 實質目標不是只低於 3.0，而是打敗 median3 的 1.41；如果 P2 只有 2.5，雖然低於 3.0，仍可能不如 B3。
- 我們會報 paired bootstrap CI，並在 sensitivity 分析變動非劣性邊界（0.3–0.9），不只看單一門檻。
- H1b 的 ρ ≥ .60 也是預先設定的「大型相關」門檻，不是 power 計算；如果只有 .40，我們會說部分成立，不會事後改門檻。

**不要說：** 「3.0 是國際標準」——這是本研究的預設門檻，不是臨床指引。

---

### Q9. 14 位受試者、383 段 clip，會不會過擬合？clip 不是獨立樣本吧？

**一句話：** 會，過擬合是主要風險；所以我們用 LOSO、inner-LOO、淺模型、少特徵與凍結 split，統計單位是受試者。

**展開：**

- Outer loop 是 leave-one-subject-out（14 折）；inner loop 在訓練折內再 LOSO 選超參數；測試受試者不參與任何選擇。
- GBM 限制樹深 ≤3、樹數 ≤300、learning rate ≤.05；特徵數量少，並用 permutation importance 與 partial dependence 檢查。
- 383 段不是 383 個獨立樣本；同一受試者的 clip 相關，推論用 subject-clustered bootstrap。
- 報告 train-test gap；如果 out-of-sample 崩掉，我們會報告，而不是回頭調到好看。

**不要說：** 「383 段足夠訓練深度模型」——有效樣本只有 14 位。

---

## C. 方法與模型

### Q10. 為什麼不用 RTMPose、ViTPose、MediaPipe 等更新的模型？

**一句話：** TOAGA 已釋出三個模型的 pose CSV；用這三個才能把「融合策略」與「pose 推論」分離，方法是 model-agnostic 的。

**展開：**

- 如果我們自己跑新模型，差異會混進 pose 版本、前處理與硬體，無法乾淨比較融合策略。
- 三個模型涵蓋 bottom-up（OpenPose）與 top-down（AlphaPose、Detectron），足以測試跨模型分歧。
- 新模型可以是第四個輸入，但那是 extension；它可能降低絕對誤差，不會自動解決「confidence 不能當權重」的問題。
- 如果時間允許，W3 可加一個新模型做 sensitivity，但不放進 H1 的必要條件。

**不要說：** 「新模型一定比較準」——在這個高齡者資料集上，我們沒有測。

---

### Q11. 光流在遮罩、遠景、光線變化下失效怎麼辦？失效會不會讓結果更糟？

**一句話：** 條件式啟用，失敗就退回 P2 並標記 `flow_failed`；不讓失敗的 flow 覆蓋 pose。

**展開：**

- 觸發條件：pose 缺幀或遮擋、calibrated reliability <0.4、跨模型事件時間差 >0.15 s。
- RAFT 與 Farnebäck 做交叉檢查；兩個不一致就不補，避免單一 flow 的錯誤。
- 失效場景：遮罩、遠景、光線變化、背景雜亂、寬鬆衣物；若失敗率 >20%，Gate 4 直接降級 P3。
- 光流只給事件時間，不給絕對尺度；所以它不會把 cadence 的絕對值帶歪。

**不要說：** 「光流可以取代 pose」——它只能補時間，不能補尺度。

---

### Q12. H3 的臨床關聯有什麼意義？n=14 能證明什麼？

**一句話：** H3 是 safety check，不是 efficacy：確認融合沒有把原本的臨床訊號洗掉。

**展開：**

- Pilot 顯示 OpenPose 雖然 MAE 11.0，但與 TUG／POMA-B 的 |ρ| 仍有 .52／.61（BBS .74）；這正好說明「關聯不等於準確」。
- H3 的標準是 |ρ| ≥ .50 或非劣性（不低於最佳單模型超過 0.10）；BBS 只做探索性。
- n=14 的 CI 很寬，所以我們不做次組、不做療效、不做跌倒預測；只說「臨床訊號是否維持」。
- 如果融合讓 MAE 變好但 |ρ| 掉很多，這也是一個重要結果：準確度與臨床關聯不是同一件事。

**不要說：** 「H3 證明融合有臨床效益」——它只證明關聯沒有被洗掉。

---

### Q13. top/bottom 兩機位為什麼不拿來做跨視角驗證？

**一句話：** 兩機位沒有硬體同步，不能配對 frame 或 event；我們把它們當 view strata，不做跨視角一致性 endpoint。

**展開：**

- 沒有同步就無法保證同一個時間點是同一個步態相位；強行配對會製造假一致性。
- 同一受試者的 top/bottom clip 也不獨立；把它們當兩個獨立樣本會低估不確定性。
- Pilot 的 `cross_view.csv` 只是探索性描述，不進 primary，也不拿來宣稱 3D 真值。
- 若未來有同步多視角，才做 triangulation 與 cross-view consistency；那是另一個研究問題。

**不要說：** 「top/bottom 可以互相驗證」——在這個資料集上不行。

---

## D. 資料、臨床與邊界

### Q14. 公開 Table1 沒有 MMSE，認知分數怎麼辦？

**一句話：** 要精確說：TOAGA 論文的方法有 MMSE，但公開的 `Table1.xlsx` 沒有這個欄位；我們不插補、不推測，H1–H3 也不需要 MMSE。

**展開：**

- 如果研究問題需要認知分層，應聯絡作者或使用其他有認知變項的資料集，而不是從 released table 猜。
- 我們不會把「沒有 MMSE」說成「TOAGA 沒有做 MMSE」；這是兩個不同的事實。
- 認知分數不在 H1–H3 的模型裡，所以缺失不影響主要終點；但它是未來延伸的限制。

**不要說：** 「TOAGA 沒有 MMSE」——要說「公開 Table1 沒有這個欄位」。

---

### Q15. 如果 H1 失敗，這篇還有貢獻嗎？

**一句話：** 有。H1b 是核心機制；如果 reliability 能預測誤差但 fusion 沒贏 median3，貢獻是可靠度估計與不確定性輸出；如果兩者都失敗，這是清楚的 negative result。

**展開：**

- 決策規則已經寫在共識書：H1 full + H1b 成功 → 方法成立；H1 partial + H1b 成功 → 可靠度為主、fusion 次要；兩者皆失敗 → 報告為什麼 confidence 與共識都不能預測誤差。
- 負面結果有價值：它會告訴社群「在這個資料集與這個誤差結構下，哪些訊號不能用」。
- 我們不會事後改故事（HARKing）；所有成功標準在正式實驗前凍結。

**不要說：** 「H1 一定會成功」——pilot 的 median3 1.41 已經是很強的 baseline。

---

### Q16. 隱私、IRB、資料治理怎麼處理？

**一句話：** 這是公開資料的 secondary analysis：TOAGA 資料 CC0、論文 CC BY 4.0；我們不收集新的人體資料、不重識別、不把 raw video／frames／pose dumps 放進 repo。

**展開：**

- 是否需要送 IRB 依校內規定確認；但研究設計上不涉及新受試者、不涉及新資料收集。
- 只保留聚合特徵與結果；原始影片、frames、pose dumps 留在 `data/`（git-ignored），不進版控。
- 若未來收集新資料，需 IRB、知情同意與 access control；影片即使遮臉，仍可能靠步態、衣著、背景重新辨識。
- 輸出一律標記「measurement / decision support，不是 diagnosis」。

**不要說：** 「公開資料就沒有隱私問題」——公開資料仍可能可辨識，仍要最小化與存取控制。

---

### Q17. OpenPose 出現 200 步／分以上的離群值怎麼處理？會不會是資料錯誤？

**一句話：** 不刪；200 約為 100 的兩倍，最可能是峰值重複偵測，但在沒有逐幀核對前，不把它當成資料錯誤。

**展開：**

- 運動學校驗把 cadence <48 或 >240 標為 `implausible` 並降權，但不讓它消失；primary 分析保留，sensitivity 排除 >160 看結論是否由它驅動。
- 200 步／分對高齡者隊列偏快，但仍在保守的合理範圍內，因此不能靠硬門檻刪除；這類 clip 由可靠度模型、跨模型偏差與 ACF 旗標處理。
- OpenPose 在 10/125 段 >140、4/125 段 >160；偏差集中在 4 位受試者。
- 正式管線會用 0.5 s 最小峰值分離、prominence、事件數與 ACF 檢查；如果還是出現 200，就輸出 quality flag。
- 我們不會把 outlier 當資料錯誤刪掉；它是「模型什麼時候會錯」的證據。

**不要說：** 「200 一定是資料壞掉」——沒有證據；比較可能是 double detection。

---

### Q18. 你的 28.6、11.9、89.2 到底是什麼層級？為什麼簡報一下說同一段影片？

**一句話：** 三個數字是三個層級：11.9 是 116 段的平均 range、89.2 是最差單段、28.6 是 14 位受試者中位數的最大 range；簡報已分開標示。

**展開：**

- **11.9：** 116 段三模型交集，逐段「最大減最小」的平均。
- **89.2：** 最差單段，OAW02 的 bottom/back 片段，OpenPose 200 vs 另兩模型 111–118。
- **28.6：** 每位受試者先取模型中位數，再取最大減最小；這是第 9 頁圖上的最大差距（OAW05）。
- 第 2 頁用 11.9 當 headline、89.2 當最差單段；第 9 頁用 9.6／28.6 搭配受試者圖，逐段數字放在右側補充。**28.6 不是「同一段影片」的差距。**

**不要說：** 「28.6 是同一段影片的最大差距」——那是 subject-level；單段最大是 89.2。

---

### Q19. 為什麼 pilot 只分析 OpenPose 的信心與偏離，不分析另外兩個模型？

**一句話：** 因為 OpenPose 是主要失效來源（MAE 11.0）且信心最高（0.85），paradox 最清楚；另外兩個模型的 r 已 .988／.995，clip-level 誤差變異很小。

**展開：**

- 我們不宣稱 AlphaPose／Detectron 的信心一定無關；restricted range 會讓 ρ 變得不穩定。
- 正式實驗會對三個模型都報 calibration curve、ρ 與預測誤差 MAE，不預設只有 OpenPose 失效。
- Pilot 的 ρ = 0.07 是「信心 vs 共識偏離」，不是「信心 vs Xsens 誤差」；後者是 H1b 要測的，而且 Xsens 只有 subject-level 參考。

**不要說：** 「所有模型的 confidence 都無效」——pilot 只對 OpenPose 做了這個診斷。

---

### Q20. 8 分鐘講 20 頁，來得及嗎？

**一句話：** 446 秒、34 秒緩衝；每頁一個主張，細節留給 Q&A。

**展開：**

- 20 頁不是 20 個主題，而是 5 個段落：問題（1–7）、pilot（8–11）、RQ（12）、方法（13–17）、實驗與結論（18–20）。
- 第 10、13、16、20 頁有取捨版：超時就砍括號內的補充，不砍結論句。
- 排練時只記「每頁有沒有在秒數內講完一句主張」，不逐字背。
- 如果第 12 頁已落後 20 秒，第 13–17 頁只講模組名字與一句話，把時間留給第 18–20 頁。

**不要說：** 「20 頁一定講得完」——重點是 7:26 的節奏與取捨，不是頁數。

---

### Q21. H1b 的 clip-level 誤差用 subject-level Xsens，會不會只是在預測受試者？

**一句話：** 這是真的風險；所以 H1b 除了 overall ρ，還會報 within-subject centered ρ，區分「跨受試者」與「受試者內」的預測力。

**展開：**

- Xsens 是一位受試者一個 cadence；clip-level 的 actual error 是「這個 clip 離該受試者的平均多遠」，不是 clip-level 3D 真值。
- 如果 reliability 只是「認得某位受試者」（例如某位受試者所有 clip 都偏），overall ρ 會被受試者間差異灌水。
- 因此同時報告：overall clip-level ρ、subject-level ρ（n=11）、以及 within-subject centered ρ（每位受試者減去自己的平均預測誤差與實際誤差）。
- 如果 overall ρ 達標但 within-subject ρ 接近 0，我們會說「可靠度主要區分受試者，而非 clip」，不會說它能預測「這一次」的誤差。

**不要說：** 「我們有 clip-level 3D 真值」——沒有；只有 subject-level Xsens 參考。

---

## 三個必背數字

| 數字 | 意義 | 層級 |
|---:|---|---|
| **11.9** | 三個模型在同一段影片的平均 cadence 差距 | 116 段 clip-level 平均 |
| **89.2** | 最差單段的 cadence 差距 | clip-level 最大 |
| **28.6** | 同一批受試者中位數的最大差距 | subject-level 最大 |

其他必背：AlphaPose r=.988／MAE 1.9；Detectron r=.995／MAE 0.9；OpenPose r=.312／MAE 11.0；median3 1.41；oracle 0.89；信心 ρ=.07（vs 共識偏離）。

---

## 絕對不能說錯的 8 件事

1. **不是「TOAGA 沒有 MMSE」**，是「公開的 `Table1.xlsx` 沒有 MMSE 欄位」。
2. **不是「top/bottom 同步」**，是「兩個機位沒有硬體同步，不做跨視角一致性 endpoint」。
3. **不是「`GaitVariables.m` 可以直接重現」**，是「互動式且原始碼不完整，B0 是文件化的 reimplementation」。
4. **不是「83 個缺 `RAnkle_conf` 的檔案都可用」**，是「改用 `LAnkle_conf` 或標記，需敏感度分析」。
5. **不是「14 位都有可用 Xsens」**，是「11 位可用，3 位校正失敗」。
6. **不是「confidence 與真值誤差無關」**，是「confidence 與共識偏離無關；真值誤差是 H1b 要測的」。
7. **不是「28.6 是同一段影片的最大差距」**，是「28.6 是 subject-level；單段最大是 89.2」。
8. **不是「P2 一定贏 median3」**，是「P2 必須在 LOSO 打敗 median3 1.41，否則 fusion 只算次要貢獻」。

---

## 回答時的三個句型

- **被問到沒做的分析：** 「這個我們沒有做；目前有的是 pilot 的描述性結果。正式實驗會用⋯⋯，如果沒過，我們會⋯⋯。」
- **被問到數字矛盾：** 「這是層級不同：⋯⋯ 是 clip-level，⋯⋯ 是 subject-level。簡報第 X 頁有標。」
- **被問到臨床宣稱：** 「我們只說 measurement／decision support，不是 diagnosis；H3 只檢查關聯是否維持，不證明療效。」

---

## 會後 48 小時要補的 Q&A

把現場被問倒的題目、評審的建議、以及自己回答不順的地方記下來，補進這份文件；下一版共識書只改「問題定義、假設、成功標準」中真正需要改的，不要因為一句質問就改門檻。
