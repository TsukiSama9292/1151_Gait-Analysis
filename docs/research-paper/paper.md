# 影片變差時的步頻量測：修復、光流與量測異常的檢查

摘要：用一般影片量高齡者的步頻很方便，但影片常有雜訊、太暗或模糊。本研究以 {{degradation_gate:primary_loss_change:n_participants|d}} 位高齡者、{{degradation_gate:conditions:clean:arms:rtmpose:n_clips|d}} 趟正面與背面走路影片，檢查影片變差會讓步頻錯多少、修復能救回多少，以及能不能用光流找出量錯的步頻。參考值來自慣性感測器。步頻損失是誤差加上罰分：量不出來算 20，誤差超過 20 步/分算 40。我們比較四個姿態模型、一種不用關節點的光流方法，以及不修復、傳統方法、自有網路、拿掉動作目標的同一網路四種處理。看結果前先凍結四項標準。影片變差使步頻損失增加 {{degradation_gate:primary_loss_change:mean|.2f}}（95% 信賴區間 {{degradation_gate:primary_loss_change:low|.2f}} 到 {{degradation_gate:primary_loss_change:high|.2f}}）；傳統修復只減少 {{restoration_comparison:restorations:classical:loss_change_from_unrestored:mean|drop .2f}}。自有網路平均減少 {{restoration_comparison:restorations:network-seed-0:loss_change_from_unrestored:mean|drop .2f}}，但沒有證實比傳統方法好，加入動作目標也沒有比較準。影片變差時光流常量不出步頻，因此抓到的嚴重錯誤少於多跑一個骨架模型。畫質變好不等於步頻變準，評估修復方法時應該直接檢查量測值。

關鍵詞：步頻、影片修復、光流、姿態估計、高齡者、量測可靠度

## 一、緒論

步頻是每分鐘走幾步。只用一台攝影機就能量步頻，對高齡者很方便 [@mehdizadeh2021]。做法通常是先用姿態模型找出關節點，再從腳踝的移動算出步伐。問題是，實際拍攝的影片常有雜訊、光線不足或晃動；關節點一旦抓錯，步頻也可能跟著錯，而且畫面上不一定看得出來。

我們先前的研究只用品質正常的影片，比較資料集附的三組骨架，並為步頻加上誤差範圍。本研究改從影像處理出發，回答三個問題：（1）影片變差會讓步頻錯多少？（2）先修復影片，步頻會不會變準？（3）不用關節點的光流，能不能提醒我們步頻量錯了？

影片修復的研究多半用畫質評分。DarkIR [@feijoo2025] 與 JFFRA [@merugu2025] 報告 PSNR、SSIM 或閃爍程度，沒有檢查修復後的量測。但是畫質變好，後續工作不一定變好：Lee 等人 [@lee2023] 在最暗的影像先增亮再估姿態，反而比不增亮差，較不暗時部分方法才有幫助；Liu 等人 [@liu2020] 發現，只做去雜訊比不處理好，但不如和後續任務一起訓練。Niculae 等人 [@niculae2024] 修正壓縮過的走路影片，看的是姿態準確度與身分辨識，不是步頻。

用步態時間評估影片處理並不是新想法。Dunn 等人 [@dunn2023] 用插幀改善步時的精密度，但處理的是影格太少，不是雜訊、變暗或模糊。不靠關節點量步頻 [@benabdelkader2002] 與偵測骨架錯誤 [@sugiyama2023] 也都有人做過。在我們查過的範圍內，沒有找到以步頻誤差比較這三種劣化的修復方法，也沒有找到用光流與骨架的步頻差距標示量測異常的研究。

近兩年的步態研究，重點也和本研究不同。RobustGait [@sayera2026] 在步行影片加入 15 種劣化，包含低光與動態模糊，但看的是身分辨識率。它指出劣化要加在彩色影片上才較接近實際情況，本研究也是這樣做。Wang 與 Bhatt [@wang2026] 用神經網路修正高齡者影片的肢段角度，修正的是量測結果，不是影像。Usman 與 Brahim [@usman2026] 從人形剪影量步頻，平均誤差 2.61 步/分，摘要沒有提到影片變差的情況。GAVD [@ranjan2025] 偵測的是走路方式異常，本研究偵測的則是步頻有沒有量錯。

本研究的貢獻有三項：

（1）**直接用步頻評估影片修復。**我們用同一批高齡者影片與同一套步頻算法，比較不修復、傳統方法與兩個自行訓練的深度學習網路。結果顯示，傳統方法與自有網路讓六種劣化的畫質都變好，但逐項看，兩者各只有一種劣化的步頻明確變準。

（2）**檢查「保留動作」的訓練目標有沒有用。**我們訓練兩個只差這個目標的修復網路。它在一般影片上只有很小的好處，也沒有讓走路影片的步頻更準。

（3）**比較光流與骨架失敗的方式。**影片嚴重變差時，光流大多拒絕輸出，骨架則仍會給出嚴重錯誤的步頻。我們也量出用光流檢查骨架能抓到多少錯誤，並說明它為什麼不夠。

我們沒有提出新的網路架構、損失函數或評分指標。四項判定標準都在看到結果前寫定，沒有達標的也完整列出。

## 二、資料與方法

### A. 資料與評分

走路影片來自 TOAGA [@mehdizadeh2022]，共 {{degradation_gate:primary_loss_change:n_participants|d}} 位高齡者、{{degradation_gate:conditions:clean:arms:rtmpose:n_clips|d}} 趟，影格率約每秒 24 到 30 格，為正面或背面視角。參考步頻來自穿在身上的慣性感測器。影片與骨架的時間由位置比對對齊，過程不看參考步頻。步頻只和時間有關，不需要把像素換算成公尺。

每趟的「損失」是步頻誤差的絕對值；量不出來算 20，誤差超過 20 步/分（稱為嚴重錯誤）算 40，因為量錯又沒發現，比量不出來更糟。先算每個人的平均，再對人平均，步頻結果的 95% 信賴區間都以人為單位。這樣可以避免某種方法靠拒絕困難的影片讓數字變好看。20 與 40 是人為設定，所以我們也列出嚴重錯誤與量得出的趟數。

![量測流程。左邊是骨架路線，右邊是不用關節點的光流路線。](figure:measurement-flow)

### B. 三種劣化

所有影格先縮到 960 像素高，再加入劣化，每種有中、重兩級：高斯雜訊（標準差 25、50）、變暗（亮度剩 40%、15%，並加入光子與讀出雜訊）、晃動造成的模糊（9、21 像素）。強度在執行任何姿態模型前就固定，之後不再更改。縮小影格對多數走路沒有影響，但不是全部：RTMPose 在縮小與原始尺寸都量得出來的 {{frame_size_check:small_minus_original:n_measured_by_both|d}} 趟中，步頻差距的中位數是 {{frame_size_check:small_minus_original:median_signed_difference_steps_min|.1f}}，但有 {{frame_size_check:small_minus_original:n_differ_over_10_steps_min|d}} 趟差超過 10 步/分。

### C. 骨架步頻與光流步頻

骨架路線比較四個姿態模型：RTMPose [@jiang2023]、ViTPose [@xu2022]、YOLOv8 與 YOLO26 [@jocher2023]；另外列出資料集附的 AlphaPose [@fang2023]、Detectron [@wu2019] 與 OpenPose [@cao2021]。各模型之後的步頻算法完全相同。

光流路線不用關節點。先找出走路的人，取身高 65% 以下的腿部範圍，用 RAFT [@teed2020] 計算相鄰影格的移動，再從左右腿移動的差別與整體移動找出重複的節奏。週期不明顯時拒絕輸出。DIS [@kroeger2016] 與 RAFT 的選擇和參數，都用其他人的影片決定，再測在被留下的那個人身上。

### D. 傳統修復與自有網路

傳統方法知道是哪一種劣化，但不知道強度。候選方法只用 REDS [@nah2019] 的畫質排名挑選，選出的是：雜訊用非局部平均 [@buades2005]；變暗用線性增亮後再去雜訊；模糊用維納濾波。

自有網路是自行訓練的小型深度學習網路，採編碼解碼架構，一次看連續五格，輸出中間那格；它不知道是哪一種劣化。輸入五格的做法來自 FastDVDnet [@tassano2020]。訓練有兩個目標：畫面接近清晰影片，以及相鄰影格的光流接近清晰影片。這種光流目標已有人使用 [@zhang2021; @merugu2025]，我們檢查的是它對步頻有沒有幫助。對照組的結構、資料、步數與種子都相同，只拿掉動作目標。

網路只用 REDS 的一般影片訓練 {{restoration_reds:training_steps|,d}} 步，沒有看過任何高齡者影片。動作目標的權重由小規模試跑決定；所有試過的權重，畫質損失都超過事先訂的上限，所以依規則取最小的 {{restoration_reds:motion_weight|.3f}}，它不是「最佳」權重。

### E. 用兩種步頻互相檢查

若光流和骨架的步頻相差超過門檻，就提醒這個步頻可能量錯。對手是「多跑一個骨架模型」。兩者的門檻都由其他人的影片決定，並讓誤報率同樣在 10% 左右再比較。RTMPose 由 ViTPose 檢查，其他三個由 RTMPose 檢查；也列出只猜一個固定步頻的結果當對照。

### F. 事先凍結的標準

四項標準（表 1）在看到任何新結果前寫定。S1 看光流能不能量原始影片；S2 看動作目標能不能減少修復後的動作誤差；S3 看自有網路能不能讓步頻更準；S4 看光流能不能抓到更多嚴重錯誤。

表：四項凍結標準與結果

| 標準 | 達標條件 | 結果 |
|----|-----------|--------|
| S1 光流步頻 | 誤差 5 步/分以內，嚴重錯誤不到 5% | 不算通過：取決於被拒絕的走路怎麼算 |
| S2 一般影片 | 動作誤差小於拿掉動作目標的網路 | 達標，但效果很小 |
| S3 走路影片 | 步頻損失小於傳統方法，也小於拿掉動作目標的網路 | 沒有達標 |
| S4 抓量測異常 | 誤報率相同時，抓到的嚴重錯誤比第二個骨架多 | 沒有達標 |

## 三、結果

### A. 原始影片

光流量得出 {{flow_validation:held_out:n_measured|d}} 趟，逐趟平均誤差 {{flow_validation:s1:mae_steps_min|.2f}} 步/分，只有 {{flow_validation:held_out:n_severe|d}} 趟嚴重錯誤；但有 {{flow_validation:s1:n_rejected|d}} 趟被拒絕。把被拒絕的也當成嚴重錯誤，比例是 {{flow_validation:s1:severe_or_rejected_frac_of_all|.0%}}，超過 5%，所以 S1 不算通過。

表 2 比較各方法。我們新跑的四個模型，都沒有比資料集附的 Detectron 與 AlphaPose 準。只猜一個固定步頻的誤差是 {{model_comparison:constant_guess:all_clips:constant guess:participant_mae_steps_min|.2f}}，比 YOLO26、OpenPose 與 YOLOv8 還小，表示這三者在這批影片上沒有提供比猜測更準的步頻。模型大小、訓練資料與挑選走路者的方法都不同，差距不能只歸因於架構。

表：原始影片的步頻誤差（共 {{model_comparison:all_clips:RTMPose:n_clips|d}} 趟；誤差先算每人平均，再對人平均，只含量得出的走路）

| 方法 | 誤差（步/分） | 嚴重錯誤 | 量得出 |
|------|-----|----|----|
| Detectron | {{model_comparison:all_clips:Detectron:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:Detectron:n_severe|d}} | {{model_comparison:all_clips:Detectron:n_measured|d}} |
| AlphaPose | {{model_comparison:all_clips:Alphapose:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:Alphapose:n_severe|d}} | {{model_comparison:all_clips:Alphapose:n_measured|d}} |
| 光流（RAFT） | {{flow_validation:held_out:participant_mae_steps_min|.2f}} | {{flow_validation:held_out:n_severe|d}} | {{flow_validation:held_out:n_measured|d}} |
| RTMPose | {{model_comparison:all_clips:RTMPose:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:RTMPose:n_severe|d}} | {{model_comparison:all_clips:RTMPose:n_measured|d}} |
| ViTPose | {{model_comparison:all_clips:ViTPose:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:ViTPose:n_severe|d}} | {{model_comparison:all_clips:ViTPose:n_measured|d}} |
| 猜固定步頻 | {{model_comparison:constant_guess:all_clips:constant guess:participant_mae_steps_min|.2f}} | {{model_comparison:constant_guess:all_clips:constant guess:n_severe|d}} | {{model_comparison:constant_guess:all_clips:constant guess:n_measured|d}} |
| YOLO26 | {{model_comparison:all_clips:YOLO26:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:YOLO26:n_severe|d}} | {{model_comparison:all_clips:YOLO26:n_measured|d}} |
| OpenPose | {{model_comparison:all_clips:OpenPose:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:OpenPose:n_severe|d}} | {{model_comparison:all_clips:OpenPose:n_measured|d}} |
| YOLOv8 | {{model_comparison:all_clips:YOLOv8:participant_mae_steps_min|.2f}} | {{model_comparison:all_clips:YOLOv8:n_severe|d}} | {{model_comparison:all_clips:YOLOv8:n_measured|d}} |

### B. 影片變差的影響

六種劣化平均使骨架步頻的損失增加 {{degradation_gate:primary_loss_change:mean|.2f}} 步/分 [{{degradation_gate:primary_loss_change:low|.2f}}, {{degradation_gate:primary_loss_change:high|.2f}}]。影響最大的是重度模糊（增加 {{degradation_gate:conditions:blur-severe:loss_change_over_pose_models:mean|.2f}}），最小的是中度變暗（增加 {{degradation_gate:conditions:dark-moderate:loss_change_over_pose_models:mean|.2f}}）。過去有研究認為姿態估計對明暗的容忍度很高 [@viswakumar2022]；我們的重度變暗還加入了暗處雜訊，損失增加 {{degradation_gate:conditions:dark-severe:loss_change_over_pose_models:mean|.2f}}。這項比較只處理走路的那幾秒，表 2 的姿態模型則處理整支影片，所以原始影片的誤差略有不同（RTMPose 為 {{degradation_gate:conditions:clean:arms:rtmpose:participant_mae_steps_min|.2f}} 與 {{model_comparison:all_clips:RTMPose:participant_mae_steps_min|.2f}}）。

兩條路線失敗的方式不同。重度變暗時，光流一趟都量不出來，但也沒有給出錯的步頻；RTMPose 仍量出 {{degradation_gate:conditions:dark-severe:arms:rtmpose:n_measured|d}} 趟，其中 {{degradation_gate:conditions:dark-severe:arms:rtmpose:n_severe|d}} 趟是嚴重錯誤。

### C. 自有網路在一般影片的表現

動作誤差是修復後與清晰影片的光流差距，由 Chu 等人 [@chu2020] 提出。原版使用 Farneback 光流；我們在訓練前發現它量大幅移動時不準，所以改以 DIS 為主、Farneback 為對照。兩者都和訓練用的 RAFT 不同，避免自己替自己打分數。種子 0 在 {{restoration_reds:s2:difference:n_videos|d}} 支沒訓練過的影片上，動作目標使誤差減少 {{restoration_reds:s2:difference:mean|drop .3f}} 像素，信賴區間不含 0，S2 達標。

但是效果很小，也不穩固（表 3）。改用 Farneback 光流評分，方向相反；兩個種子平均，PSNR 也降低約 {{restoration_reds:comparisons:full_minus_no_motion:six_conditions:psnr_db:mean|drop .2f}} dB。和完全不修復相比，自有網路的 DIS 動作誤差也沒有減少（兩個種子平均，差距 {{restoration_reds:comparisons:full_minus_none:six_conditions:dis_all_px:mean|+.3f}} 像素，區間 {{restoration_reds:comparisons:full_minus_none:six_conditions:dis_all_px:low|+.3f}} 到 {{restoration_reds:comparisons:full_minus_none:six_conditions:dis_all_px:high|+.3f}}）。因此我們只說 S2 依凍結標準達標，不說動作目標確實有效。

表：動作目標的效果（有動作目標減沒有，單位像素，括號為以影片為單位的 95% 信賴區間；負值表示變好）

| 種子 | DIS 光流 | Farneback 光流 |
|--|--------|--------|
| 0 | {{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:dis_all_px:mean|+.3f}} [{{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:dis_all_px:low|+.3f}}, {{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:dis_all_px:high|+.3f}}] | {{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:farneback_all_px:mean|+.3f}} [{{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:farneback_all_px:low|+.3f}}, {{restoration_reds:full_minus_no_motion_by_seed:seed-0:six_conditions:farneback_all_px:high|+.3f}}] |
| 1 | {{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:dis_all_px:mean|+.3f}} [{{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:dis_all_px:low|+.3f}}, {{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:dis_all_px:high|+.3f}}] | {{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:farneback_all_px:mean|+.3f}} [{{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:farneback_all_px:low|+.3f}}, {{restoration_reds:full_minus_no_motion_by_seed:seed-1:six_conditions:farneback_all_px:high|+.3f}}] |

![公開影片 REDS 的重度劣化與修復結果（固定取第一支驗證影片的正中間一格，沒有挑選）。](figure:restoration-example)

### D. 修復後的步頻

傳統修復讓六種劣化的畫質都變好（表 4），步頻損失平均減少 {{restoration_comparison:restorations:classical:loss_change_from_unrestored:mean|drop .2f}} [{{restoration_comparison:restorations:classical:loss_change_from_unrestored:high|drop .2f}}, {{restoration_comparison:restorations:classical:loss_change_from_unrestored:low|drop .2f}}]，但仍比原始影片多 {{restoration_comparison:restorations:classical:loss_change_from_clean:mean|.2f}}。改善主要來自重度模糊，其他五種單獨看，信賴區間都包含 0；分模型看，也只有 RTMPose 的區間不含 0。這些分項沒有校正多重比較。例如中度雜訊的 PSNR 由 {{restoration_comparison:quality:noise-moderate/none:full_frame_psnr_db|.1f}} 升到 {{restoration_comparison:quality:noise-moderate/classical/noise:full_frame_psnr_db|.1f}} dB，嚴重錯誤卻沒有減少。

表：修復前後的畫質與量測，每格依序為不修復 / 傳統方法 / 自有網路（PSNR 單位 dB；嚴重錯誤與量得出為四個姿態模型合計，各 400 次；光流為 100 趟中量得出的趟數）

| 劣化 | PSNR | 嚴重錯誤 | 量得出 | 光流 |
|---------------------|--------------------------|----------------------------------|-----------------------------------|----------------------------|
| 雜訊中 | {{restoration_comparison:quality:noise-moderate/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:noise-moderate/classical/noise:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:noise-moderate/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:noise-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:noise-moderate/classical/noise:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:noise-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:noise-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:noise-moderate/classical/noise:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:noise-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:noise-moderate:arms:flow:n_measured|d}}/{{restoration_comparison:results:noise-moderate/classical/noise:arms:flow:n_measured|d}}/{{restoration_comparison:results:noise-moderate/network-seed-0:arms:flow:n_measured|d}} |
| 雜訊重 | {{restoration_comparison:quality:noise-severe/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:noise-severe/classical/noise:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:noise-severe/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:noise-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:noise-severe/classical/noise:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:noise-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:noise-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:noise-severe/classical/noise:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:noise-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:noise-severe:arms:flow:n_measured|d}}/{{restoration_comparison:results:noise-severe/classical/noise:arms:flow:n_measured|d}}/{{restoration_comparison:results:noise-severe/network-seed-0:arms:flow:n_measured|d}} |
| 變暗中 | {{restoration_comparison:quality:dark-moderate/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:dark-moderate/classical/dark:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:dark-moderate/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:dark-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:dark-moderate/classical/dark:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:dark-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:dark-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:dark-moderate/classical/dark:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:dark-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:dark-moderate:arms:flow:n_measured|d}}/{{restoration_comparison:results:dark-moderate/classical/dark:arms:flow:n_measured|d}}/{{restoration_comparison:results:dark-moderate/network-seed-0:arms:flow:n_measured|d}} |
| 變暗重 | {{restoration_comparison:quality:dark-severe/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:dark-severe/classical/dark:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:dark-severe/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:dark-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:dark-severe/classical/dark:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:dark-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:dark-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:dark-severe/classical/dark:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:dark-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:dark-severe:arms:flow:n_measured|d}}/{{restoration_comparison:results:dark-severe/classical/dark:arms:flow:n_measured|d}}/{{restoration_comparison:results:dark-severe/network-seed-0:arms:flow:n_measured|d}} |
| 模糊中 | {{restoration_comparison:quality:blur-moderate/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:blur-moderate/classical/blur:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:blur-moderate/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:blur-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:blur-moderate/classical/blur:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:blur-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:blur-moderate:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:blur-moderate/classical/blur:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:blur-moderate/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:blur-moderate:arms:flow:n_measured|d}}/{{restoration_comparison:results:blur-moderate/classical/blur:arms:flow:n_measured|d}}/{{restoration_comparison:results:blur-moderate/network-seed-0:arms:flow:n_measured|d}} |
| 模糊重 | {{restoration_comparison:quality:blur-severe/none:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:blur-severe/classical/blur:full_frame_psnr_db|.0f}}/{{restoration_comparison:quality:blur-severe/network-seed-0:full_frame_psnr_db|.0f}} | {{degradation_gate:conditions:blur-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:blur-severe/classical/blur:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}/{{restoration_comparison:results:blur-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} | {{degradation_gate:conditions:blur-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:blur-severe/classical/blur:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}/{{restoration_comparison:results:blur-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} | {{degradation_gate:conditions:blur-severe:arms:flow:n_measured|d}}/{{restoration_comparison:results:blur-severe/classical/blur:arms:flow:n_measured|d}}/{{restoration_comparison:results:blur-severe/network-seed-0:arms:flow:n_measured|d}} |

自有網路和不修復相比，步頻損失平均減少 {{restoration_comparison:restorations:network-seed-0:loss_change_from_unrestored:mean|drop .2f}} [{{restoration_comparison:restorations:network-seed-0:loss_change_from_unrestored:high|drop .2f}}, {{restoration_comparison:restorations:network-seed-0:loss_change_from_unrestored:low|drop .2f}}]，但 S3 沒有達標，兩項比較都沒有通過（圖 3）。和傳統方法的差距是 {{restoration_comparison:s3:differences:network-seed-0_minus_classical:mean|+.2f}} [{{restoration_comparison:s3:differences:network-seed-0_minus_classical:low|+.2f}}, {{restoration_comparison:s3:differences:network-seed-0_minus_classical:high|+.2f}}]，區間包含 0；和拿掉動作目標的網路相比是 {{restoration_comparison:s3:differences:network-seed-0_minus_network-no-motion-seed-0:mean|+.2f}} [{{restoration_comparison:s3:differences:network-seed-0_minus_network-no-motion-seed-0:low|+.2f}}, {{restoration_comparison:s3:differences:network-seed-0_minus_network-no-motion-seed-0:high|+.2f}}]，加入動作目標反而略差。網路也不是每項都改善：六種劣化單獨看，只有重度雜訊的區間不含 0；重度模糊時，量得出的次數由 {{degradation_gate:conditions:blur-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}} 增為 {{restoration_comparison:results:blur-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_measured|sum d}}，嚴重錯誤也由 {{degradation_gate:conditions:blur-severe:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}} 增為 {{restoration_comparison:results:blur-severe/network-seed-0:arms:rtmpose,vitpose,yolov8,yolo26:n_severe|sum d}}。用在沒有劣化的影片時，損失變化是 {{restoration_comparison:results:clean/network-seed-0:loss_change_over_pose_models:mean|+.2f}} [{{restoration_comparison:results:clean/network-seed-0:loss_change_over_pose_models:low|+.2f}}, {{restoration_comparison:results:clean/network-seed-0:loss_change_over_pose_models:high|+.2f}}]，沒有看到明顯的副作用。修復劣化影片後，仍比原始影片多 {{restoration_comparison:restorations:network-seed-0:loss_change_from_clean:mean|.2f}}。

拿掉動作目標的網路，和不修復相比減少 {{restoration_comparison:restorations:network-no-motion-seed-0:loss_change_from_unrestored:mean|drop .2f}} [{{restoration_comparison:restorations:network-no-motion-seed-0:loss_change_from_unrestored:high|drop .2f}}, {{restoration_comparison:restorations:network-no-motion-seed-0:loss_change_from_unrestored:low|drop .2f}}]，和傳統方法的差距是 {{restoration_comparison:restoration_differences:network-no-motion-seed-0_minus_classical:mean|+.2f}} [{{restoration_comparison:restoration_differences:network-no-motion-seed-0_minus_classical:low|+.2f}}, {{restoration_comparison:restoration_differences:network-no-motion-seed-0_minus_classical:high|+.2f}}]。這項比較不是事先訂的標準，只能當成值得再驗證的線索。

換一組隨機種子重新訓練後，只量三種重度劣化，結論相同：自有網路和不修復相比是 {{restoration_comparison:partial_restorations:network-seed-1:loss_change_from_unrestored:mean|+.2f}} [{{restoration_comparison:partial_restorations:network-seed-1:loss_change_from_unrestored:low|+.2f}}, {{restoration_comparison:partial_restorations:network-seed-1:loss_change_from_unrestored:high|+.2f}}]，和傳統方法相比是 {{restoration_comparison:partial_restorations:network-seed-1:minus_full_restorations:classical:mean|+.2f}} [{{restoration_comparison:partial_restorations:network-seed-1:minus_full_restorations:classical:low|+.2f}}, {{restoration_comparison:partial_restorations:network-seed-1:minus_full_restorations:classical:high|+.2f}}]，和拿掉動作目標相比是 {{restoration_comparison:partial_restorations:network-seed-1:minus_partial_restorations:network-no-motion-seed-1:mean|+.2f}} [{{restoration_comparison:partial_restorations:network-seed-1:minus_partial_restorations:network-no-motion-seed-1:low|+.2f}}, {{restoration_comparison:partial_restorations:network-seed-1:minus_partial_restorations:network-no-motion-seed-1:high|+.2f}}]。後兩個區間都包含 0。

![步頻損失的配對差距，線段為 95% 信賴區間，負值表示變好。最上面兩列是 S3 的判定依據；其餘為和不修復比較。網路為種子 0。](figure:loss-changes)

### E. 抓出量錯的步頻

劣化影片中有 {{cross_check:degraded_video:0.1:flow:n_severe|d}} 個嚴重錯誤，來自 {{cross_check:degraded_video:0.1:flow:n_severe_clips|d}} 趟走路；同一趟最多重複計算 24 次。誤報率都在 10% 左右時，光流抓到 {{cross_check:s4:caught:flow|d}} 個，第二個骨架抓到 {{cross_check:s4:caught:second_skeleton|d}} 個，S4 沒有達標。光流漏掉的錯誤中，有 {{cross_check:degraded_video:0.1:flow:n_severe_judge_refused|d}} 個是因為它自己也量不出步頻，無從比較。事後來看，光流量得出步頻時幾乎都能抓到錯誤，問題在於影片變差後它很少量得出來。

只猜一個固定步頻當裁判，反而抓到 {{cross_check:s4:caught:constant_guess|d}} 個。這表示嚴重錯誤大多偏離這群人的正常步頻，簡單的合理範圍檢查可能就能抓到多數。不過這群人的步頻彼此接近，換成步頻差異大的族群，效果可能不同。

### F. 延伸檢查

（1）**另一個資料集。** Health&Gait [@zafra2025] 是側面影片，光流圖由資料集提供，所以讀法另外設計。對 {{health_gait_flow:agreement_with_ankle_distance:all:flow:n_participants|d}} 位沒看過的人，和同一段影片的骨架腳踝距離平均相差 {{health_gait_flow:agreement_with_ankle_distance:all:flow:mean_absolute_difference_steps_min|.1f}} 步/分（只看動作、不看腿部寬度時是 {{health_gait_flow:agreement_with_ankle_distance:all:motion_only:mean_absolute_difference_steps_min|.1f}}）；和地面感測器的參考步頻則平均相差 {{health_gait_flow:against_references:primary:all:methods:flow:participant_mae:mean|.1f}} 步/分（{{health_gait_flow:against_references:primary:all:methods:flow:n_participants|d}} 人），但參考值來自不同次的走路，兩者的差距包含每次走路的變化。（2）**脈衝神經網路。** 同一個資料集沒有劣化的側面影片中，判斷骨架步頻有沒有量錯時，「骨架與光流相差多少」這個簡單門檻的 AUC 是 {{anomaly_networks:methods:threshold:auc|mean .3f}}，高於脈衝網路 {{anomaly_networks:methods:spiking_network:auc|mean .3f}} 與一般循環網路 {{anomaly_networks:methods:ordinary_network:auc|mean .3f}}。在語音資料上，循環式脈衝網路也不如一般的 LSTM [@cramer2022]。（3）**左右腳修正。** 用光流修正左右腳標記，損失變化最大的 YOLO26 是 {{label_repair:models:YOLO26:flow:loss_change:mean|+.2f}}（{{label_repair:models:YOLO26:flow:loss_change:low|+.2f}} 到 {{label_repair:models:YOLO26:flow:loss_change:high|+.2f}}），四個模型的信賴區間都包含 0，沒有證實有用。（4）**和臨床量表的關係。** 只有 {{clinical_trends:n_participants|d}} 人資料足夠，所有區間都包含 0，不能下結論。

## 四、討論與限制

本研究最重要的發現是：**畫質分數不能代替量測檢查。**傳統修復讓六種劣化的 PSNR 都上升，但多數劣化沒有證據顯示步頻變準；量得出來的走路變多，嚴重錯誤只略為減少。若只看畫質，會以為問題已經解決。

自有網路不知道是哪一種劣化，仍然比不修復準，值得繼續研究；但 11 人的資料沒有證實它勝過傳統方法。動作目標在一般影片上只在 DIS 評分中有很小的好處，到了走路影片也沒有讓步頻更準。可能的原因是動作目標平均整個畫面，而步頻只看腿部；這個解釋還沒有驗證。

光流不適合單獨取代骨架，但它的失敗方式比較安全：看不清楚時多半拒絕，而不是給出錯的數字。實際使用時，也許可以先用合理範圍擋下離譜的步頻，再看不同骨架是否一致，影片太差就重拍；這個組合流程還沒有測試過。

限制如下。（1）只有 {{degradation_gate:primary_loss_change:n_participants|d}} 位參與者，同一人的多趟走路不能當成更多人；每人只有一個參考步頻，誤差也包含每趟走路的變化。這批影片在先前的研究已經看過，所以 S1 不是獨立驗證。（2）劣化是用程式加入的，實際的昏暗與模糊更複雜；維納濾波使用的直線模糊模型和劣化相同，條件對它有利。（3）傳統方法知道劣化種類，網路不知道；另一方面，傳統方法是用 REDS 驗證影片挑選的，在這些影片上較占便宜；S2 只比較兩個網路，不受影響。（4）以每秒 30 格、每分鐘 110 步計算，一個步態週期（兩步）差一格，步頻就差約 3 步/分；多趟平均可以看出更小的差別，但單趟很難。（5）縮小影格會改變少數走路的步頻，而且只用 RTMPose 檢查過；網路只試一種小型結構；走路影片只有種子 0 量完六種劣化，種子 1 只量重度。（6）沒有用步頻誤差直接訓練，因為 11 人不足以同時訓練與測試。

本研究只做量測與決策支援，不能用來診斷、預測跌倒或判斷治療效果。

## 五、結論

回到緒論的三個問題。（1）影片變差會讓步頻明顯變不準，損失平均增加 {{degradation_gate:primary_loss_change:mean|.2f}}。（2）先修復有幫助，但只救回一部分：傳統方法減少 {{restoration_comparison:restorations:classical:loss_change_from_unrestored:mean|drop .2f}}，自有網路減少 {{restoration_comparison:restorations:network-seed-0:loss_change_from_unrestored:mean|drop .2f}}；自有網路沒有證實勝過傳統方法，動作目標也沒有讓步頻更準。（3）光流不足以提醒步頻量錯了：影片變差時它常量不出來，{{cross_check:degraded_video:0.1:flow:n_severe|d}} 個嚴重錯誤只抓到 {{cross_check:s4:caught:flow|d}} 個。

因此，畫質變好不能當成量測變準的證據。建議評估影片修復時，除了畫質，也直接回報後續量測的誤差、拒絕比例與嚴重錯誤。

未來可以用物理模擬產生有正確步頻的走路影片，擴充訓練與測試資料；也可以把步頻誤差放進訓練目標，並在真實的昏暗與晃動影片上驗證。

程式碼、設定與彙總結果公開於專案儲存庫；含參與者影像或個人結果的檔案不公開。
