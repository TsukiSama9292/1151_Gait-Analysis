"""劣化比較共用的名稱；不需要影像套件，讀結果的指令也能使用。"""

CLEAN = "clean"
# 規格 D3 凍結的六種條件；參數在 ``degradation.FROZEN_CONDITIONS``。
DEGRADED_CONDITIONS = (
    "noise-moderate",
    "noise-severe",
    "dark-moderate",
    "dark-severe",
    "blur-moderate",
    "blur-severe",
)
DEGRADATION_KINDS = ("noise", "dark", "blur")
CONDITIONS = (CLEAN, *DEGRADED_CONDITIONS)
# 修復方式的名稱：不修復、傳統方法。
NO_RESTORATION = "none"
CLASSICAL = "classical"
# 規格 D4 的四個新姿態模型。
NEW_POSE_MODELS = ("rtmpose", "vitpose", "yolov8", "yolo26")
# 每段影片的雜訊由這個種子、條件、影片名稱與起點推得。
DEGRADATION_SEED = 20261224
