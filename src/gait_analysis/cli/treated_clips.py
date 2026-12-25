"""對報告分析的走路套用一種劣化，同一批影格交給所有姿態模型與選定的光流。

只讀影片、對時結果與已凍結的光流設定，不讀參考步頻。每種條件輸出一份步頻結果；姿態檔另外
存放，屬於參與者資料，只能留在本機。``--condition clean`` 是同樣流程、不加
劣化的對照。每支影片完成就存檔，中斷後用相同指令重跑會接續。

Usage:
    uv run gait treated-clips --condition noise-severe \
        --alignment data/derived/runs/clip_alignment.json --videos-dir data/derived/toaga_videos \
        --clean-poses-dir data/derived/poses/rtmpose \
        --flow-choice data/derived/runs/flow_validation.json \
        --out-dir data/derived/treated/noise-severe
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from gait_analysis.conditions import (
    CLASSICAL,
    CLEAN,
    CONDITIONS,
    DEGRADATION_KINDS,
    NEW_POSE_MODELS,
    NO_RESTORATION,
    network_restoration,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    config_hash,
    display_path,
    new_run_manifest,
    package_versions,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.walker import ClipSpan

REPO_ROOT = Path(__file__).resolve().parents[3]
RESTORATION_WORKERS = 6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True, help="影片條件")
    parser.add_argument("--alignment", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--videos-dir", type=Path, required=True, help="來源影片的資料夾")
    parser.add_argument(
        "--clean-poses-dir", type=Path, required=True, help="原始影片的姿態檔，用來找腿部範圍"
    )
    parser.add_argument("--flow-choice", type=Path, required=True, help="flow-validate 的結果")
    parser.add_argument("--out-dir", type=Path, required=True, help="輸出資料夾")
    restorer = parser.add_mutually_exclusive_group()
    restorer.add_argument(
        "--restoration-choice", type=Path, help="choose-restoration 的結果；提供時套用傳統修復"
    )
    restorer.add_argument(
        "--network", type=Path, help="train-restoration 的輸出資料夾；提供時套用自有網路"
    )
    parser.add_argument(
        "--restore-as",
        choices=DEGRADATION_KINDS,
        help="套用針對哪種劣化的方法；只有原始影片需要指定",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.flow_cadence import settings_grid
        from gait_analysis.flow_methods import make_flow_method
        from gait_analysis.pose_models import PoseRunner, pose_model, share_detectors
        from gait_analysis.restoration import RestorationConfig, restore_frames
        from gait_analysis.treatment import (
            MeasurementConfig,
            TreatmentConfig,
            measure_treated_video,
        )
        from gait_analysis.video_poses import load_video_poses, save_video_poses
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision --group pose")

    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    wanted = [clip for clip in alignment["clips"] if clip["in_report_analysis"]]
    by_video: dict[str, list[dict]] = {}
    for clip in sorted(wanted, key=lambda clip: (clip["video"], clip["start_s"] or 0.0)):
        if clip["aligned"]:
            by_video.setdefault(clip["video"], []).append(clip)
    if not by_video:
        parser.error("對時結果中沒有可用的走路")
    videos = {name: args.videos_dir / f"{name}.mp4" for name in by_video}
    clean_poses = {name: args.clean_poses_dir / f"{name}.npz" for name in by_video}
    missing = [p.name for p in (*videos.values(), *clean_poses.values()) if not p.is_file()]
    if missing:
        parser.error(f"找不到檔案：{', '.join(missing)}")
    choice = json.loads(args.flow_choice.read_text(encoding="utf-8"))
    if choice["alignment_run_id"] != alignment["run_id"]:
        parser.error("光流設定來自不同的對時結果")
    frozen = choice["frozen_choice"]
    kind = None if args.condition == CLEAN else args.condition.split("-")[0]
    if args.restoration_choice is None and args.restore_as is not None:
        parser.error("--restore-as 需要搭配 --restoration-choice")
    restore, restoration = None, {"restoration": NO_RESTORATION}
    if args.network is not None:
        try:
            from gait_analysis.restoration_net import (
                load_network,
                read_training,
                restore_with_network,
                training_settings,
            )

            trained = read_training(args.network)
            network = load_network(args.network / "network.pt", device=args.device)
        except ModuleNotFoundError as exc:
            parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group flow")
        except (StageError, OSError, ValueError) as exc:
            parser.error(str(exc))
        if trained["git_dirty"]:
            parser.error("網路是用尚未提交的程式碼訓練的")
        training = trained["config"]["training"]
        restore = partial(restore_with_network, network=network)
        restoration = {
            "restoration": network_restoration(training["motion_weight"], training["seed"]),
            "restoration_config": {
                **{name: training[name] for name in ("motion_weight", "seed", "steps")},
                "other_settings_sha256": config_hash(
                    training_settings(trained, without=("motion_weight", "seed"))
                ),
            },
            "restoration_source": trained["run_id"],
        }
    elif args.restoration_choice is not None:
        restored_as = args.restore_as or kind
        if restored_as is None:
            parser.error("修復原始影片時必須指定 --restore-as")
        if kind is not None and restored_as != kind:
            parser.error("修復方法必須針對這種劣化")
        chosen = json.loads(args.restoration_choice.read_text(encoding="utf-8"))
        if chosen["git_dirty"]:
            parser.error("修復方法的選擇結果來自尚未提交的程式碼")
        method = RestorationConfig(**chosen["chosen"][restored_as]["config"])
        restore = partial(restore_frames, config=method, workers=RESTORATION_WORKERS)
        restoration = {
            "restoration": CLASSICAL,
            "restored_as": restored_as,
            "restoration_config": asdict(method),
            "restoration_source": chosen["run_id"],
        }
    treatment = TreatmentConfig(args.condition)
    measurement = MeasurementConfig(settings_grid()[frozen["setting"]])
    if _as_json(asdict(measurement.flow)) != frozen["config"]:
        parser.error("光流設定和凍結時不同")
    models = {name: pose_model(name, device=args.device) for name in NEW_POSE_MODELS}
    if any(model.config.frame_height_px != treatment.height_px for model in models.values()):
        parser.error("姿態模型的影格高度和劣化用的不同")

    weights_dir = args.repo_root / "data" / "derived" / "models"
    out, parts_dir = args.out_dir / "treated.json", args.out_dir / "videos"
    runners: dict[str, PoseRunner] = {}
    try:
        flow = make_flow_method(frozen["method"], weights_dir, device=args.device)
        if flow.settings != frozen["method_settings"]:
            parser.error("光流方法的設定和凍結時不同")
        measured_with = _as_json(
            {
                "pose_models": {name: model.record() for name, model in models.items()},
                "flow_method": {"name": flow.name, **flow.settings},
                **asdict(measurement),
            }
        )
        manifest = new_run_manifest(
            config={
                "treatment": asdict(treatment),
                **restoration,
                "measurement": measured_with,
            },
            input_paths=[
                args.alignment,
                args.flow_choice,
                *([args.restoration_choice] if args.restoration_choice else []),
                *([args.network / "network.pt"] if args.network else []),
                *videos.values(),
                *clean_poses.values(),
            ],
            seed=treatment.seed,
            repo_root=args.repo_root,
            ignore_paths=[args.out_dir],
            notes={
                "stage": "treated_clips",
                "view": "frontal",
                "reference_cadence_used": False,
                "calibration_status": "not_applicable",
            },
        )
        # 設定、程式或輸入有任何不同，就不沿用上次的部分結果。
        run_key = config_hash(
            [manifest.config_sha256, manifest.git_commit, manifest.git_dirty]
            + [record.sha256 for record in manifest.inputs]
        )
        rows, pose_paths, n_new, started = [], [], 0, time.monotonic()
        for video_name, clips in by_video.items():
            paths = {name: args.out_dir / name / f"{video_name}.npz" for name in models}
            part_path = parts_dir / f"{video_name}.json"
            finished = _finished_part(part_path, run_key, paths)
            if finished is not None:
                rows += finished["clips"]
                pose_paths += [paths[name] for name in finished["poses"]]
                print(json.dumps({"video": video_name, "skipped": "finished"}), flush=True)
                continue
            for name, model in models.items():
                if name not in runners:
                    runners[name] = PoseRunner(model, weights_dir)
            share_detectors(runners.values())
            measured, poses = measure_treated_video(
                videos[video_name],
                [ClipSpan.from_alignment(clip) for clip in clips],
                load_video_poses(clean_poses[video_name]),
                treatment,
                measurement,
                runners,
                flow,
                restore,
            )
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.unlink(missing_ok=True)
                if name in poses:
                    save_video_poses(path, poses[name])
                    pose_paths.append(path)
            own = [
                {
                    "clip_key": clip["clip_key"],
                    "video": video_name,
                    "n_frames": result.n_frames,
                    "n_frames_not_restored": result.n_frames_not_restored,
                    "quality": asdict(result.quality),
                    "flow": asdict(result.flow),
                    "pose": {name: asdict(cadence) for name, cadence in result.pose.items()},
                }
                for clip, result in zip(clips, measured, strict=True)
            ]
            hashes = {name: sha256_file(paths[name]) for name in poses}
            write_json_atomic(part_path, {"run_key": run_key, "poses": hashes, "clips": own})
            rows += own
            n_new += sum(row["n_frames"] for row in own)
            speed = round(n_new / (time.monotonic() - started), 1)
            print(json.dumps({"video": video_name, "frames_per_s": speed}), flush=True)
    except ModuleNotFoundError as exc:
        parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group pose")
    except StageError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        for runner in runners.values():
            runner.close()

    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": alignment["run_id"],
        "condition": args.condition,
        **restoration,
        "measurement": measured_with,
        "calibration_status": "not_applicable",
        "not_aligned": sorted(clip["clip_key"] for clip in wanted if not clip["aligned"]),
        "clips": rows,
    }
    write_json_atomic(out, payload)
    manifest.packages.update(package_versions(("av", "opencv-python-headless")))
    manifest.packages.update(flow.packages)
    for runner in runners.values():
        manifest.packages.update(runner.packages)
    manifest.notes["frames"] = {
        "expected": sum(row["flow"]["n_expected_frames"] or 0 for row in rows),
        "treated": sum(row["n_frames"] for row in rows),
    }
    for path in (out, *pose_paths):
        manifest.record_output(path, display_path=display_path(path, args.repo_root))
    manifest.mark_finished()
    manifest.write(out.with_suffix(".manifest.json"))
    print(json.dumps({"n_clips": len(rows), **manifest.notes["frames"]}))
    return 0


def _as_json(value: object) -> dict:
    """和存檔後再讀回來相同的形式，才能直接比較。"""

    return json.loads(json.dumps(value))


def _finished_part(path: Path, run_key: str, poses: dict[str, Path]) -> dict | None:
    """上次完成、設定相同而且姿態檔沒有變的部分結果。"""

    if not path.is_file():
        return None
    part = json.loads(path.read_text(encoding="utf-8"))
    unchanged = part["run_key"] == run_key and all(
        poses[name].is_file() and sha256_file(poses[name]) == wanted
        for name, wanted in part["poses"].items()
    )
    return part if unchanged else None


if __name__ == "__main__":
    sys.exit(main())
