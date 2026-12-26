"""量測一段來源影片的光流步頻，不使用任何關節點。

量不出來時仍會寫出結果檔，內容包含拒絕的階段與原因，並以代碼 1 結束。

Usage:
    uv run gait flow-cadence --video <影片> --out <結果.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.external import EXTERNAL_VIEWS
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="來源影片（只讀取，不修改）")
    parser.add_argument("--out", type=Path, required=True, help="結果 JSON 的位置")
    parser.add_argument("--view", choices=EXTERNAL_VIEWS, default="unknown", help="相機視角")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    # 影像套件屬於選用群組，延後載入才不會影響其他操作。
    try:
        from gait_analysis.flow_cadence import (
            FlowCadenceConfig,
            measure_flow_cadences,
            rejected_decode,
        )
        from gait_analysis.flow_methods import DisFlow
        from gait_analysis.video import VideoDecodeConfig, VideoDecodeError, decode_video
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision")

    if not args.video.is_file():
        parser.error(f"找不到影片：{args.video}")
    decode_config, flow_config, method = VideoDecodeConfig(), FlowCadenceConfig(), DisFlow()
    manifest_path = args.out.with_suffix(".manifest.json")
    if args.video.resolve() in (args.out.resolve(), manifest_path.resolve()):
        parser.error("輸出位置和來源影片相同；原始影片不得覆寫")
    manifest = new_run_manifest(
        config={
            "decode": asdict(decode_config),
            "flow": asdict(flow_config),
            "method": {"name": method.name, **method.settings},
        },
        input_paths=[args.video],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "flow_cadence", "flow_method": "opencv_dis", "view": args.view},
    )
    manifest.packages.update(package_versions(("av", "opencv-python-headless")))

    try:
        video = decode_video(args.video, decode_config)
        (result,) = measure_flow_cadences(video, (flow_config,), method, view=args.view)
    except VideoDecodeError as exc:
        result = rejected_decode(exc, args.view)

    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "result": asdict(result),
    }
    write_json_atomic(args.out, payload)
    manifest.notes["frames"] = {
        "expected": result.n_expected_frames,
        "decoded": result.n_decoded_frames,
        "flow_pairs": result.n_flow_pairs,
    }
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
