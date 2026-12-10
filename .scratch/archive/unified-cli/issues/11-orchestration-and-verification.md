# 11 — 編排、守衛放行與驗收

**What to build:** 主鏈與全量編排指令可依賴順序執行全部步驟：上游必填輸入由編排層統一傳遞，任一步失敗即停並顯示摘要；受守衛的操作接受顯式放行旗標且如實記錄。文件改寫為新入口寫法，並完成兩層驗證作為本功能完成定義。

**Blocked by:** 10 — 講稿與簡報收編.

**Status:** completed

- [x] 主鏈編排可由上游必填輸入一路執行到簡報，步驟順序與依賴正確
- [x] 全量編排涵蓋輔助分析（報告步驟要求全部分析產物連結新鮮上游 run_id，故主鏈編排亦包含五項輔助分析），資料下載與外部運輸不在預設編排內
- [x] 任一步失敗即停止、不以舊產物跑下游，摘要顯示已完成與失敗步驟
- [x] 放行旗標僅顯式提供時生效，工作清單如實記錄工作樹狀態
- [x] 快驗證通過：全套測試綠燈、每項操作說明可讀、既有產物為輸入的暫存輸出（calibration/report/speaker）正常生成且不覆寫正式產物，其餘操作由遷移後的入口測試覆蓋
- [x] 本機真實驗證（下游 fusion→deck 全鏈）：以本機公開資料跑通到簡報，數值與既有正式產物零非揮發差異，結果留有紀錄；parity/reliability 兩步的上游 pilot 輸入不在本 checkout，待補齊後重跑（見 Comments）
- [x] 文件與外部運輸協定所述執行方式全部改為新入口寫法
- [x] 全套測試與檢查保持綠燈


## Comments

驗證紀錄（2026-12-10）：

- Tier 1 快驗證通過：全套 pytest 綠燈、21 個命令（含 canonical/all）`--help` 全數可讀、暫存輸出跑通 calibration/report/speaker（deck 在暫存路徑因 visuals registry 與新 report run_id 不符而正確拒絕）。
- Tier 2 本機真實驗證：以本機 TOAGA 資料由 fusion 起，依序重跑 fusion、internal、calibration、weights、agreement、transport、camera-stratified、stress、window-sweep、report、visuals、speaker-script、deck（全程 `--allow-dirty`），全部產出新鮮 canonical 角色產物並成功組裝簡報；與重跑前已提交產物逐欄比對，非揮發欄位（排除 run_id、時間戳、hash、git_dirty、code_commit、姿態路徑顯示）數值差異為零。
- 環境限制：parity/reliability 的上游 pilot CSV（sequence_features.csv、subject_xsens.csv、excluded.csv）不在本 checkout 的資料集中，無法在本機重跑該兩步；其入口由單元測試與遷移的逐字一致性覆蓋。補齊 pilot 輸入後應再由 canonical 入口完整重跑一次。
- 實跑中發現報告步驟要求全部分析產物與新鮮上游 run_id 連結一致；canonical 與 all 兩種編排因此包含相同步驟組合（名稱保留），spec D7 與本票驗收已同步修正註記。
