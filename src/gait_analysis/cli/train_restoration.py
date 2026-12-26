"""訓練自有的影片修復網路；只使用 REDS 公開影片，不使用任何步行影片。

中斷後以相同的程式版本與指令再執行一次，就從最後的存檔接續；已完成的訓練不會重寫。
輸出 ``network.pt`` 是修復用的權重，``training.json`` 記錄每段步數的平均誤差。

Usage:
    uv run gait train-restoration --reds-zip data/external/reds/train_sharp.zip \
        --steps 100000 --motion-weight 0.01 --seed 0 --out-dir data/derived/restoration/full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from pickle import UnpicklingError
from statistics import fmean
from typing import TYPE_CHECKING, Any

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)

if TYPE_CHECKING:
    from gait_analysis.restoration_training import StepLoss

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = "checkpoint.pt"
NETWORK = "network.pt"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reds-zip", type=Path, required=True, help="REDS 清晰影片的壓縮檔")
    parser.add_argument("--videos", nargs="+", help="只用這些影片訓練；預設為全部")
    parser.add_argument("--steps", type=int, required=True, help="訓練步數，開始前固定")
    parser.add_argument("--motion-weight", type=float, required=True, help="0 表示拿掉動作目標")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True, help="輸出資料夾")
    parser.add_argument("--stop-after", type=int, help="做到第幾步先停下，之後可以接續")
    parser.add_argument("--save-every", type=int, default=1000, help="每幾步存檔一次")
    parser.add_argument("--workers", type=int, default=4, help="產生樣本的程序數")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--crop-px", type=int, default=192)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        import torch
        from torch.utils.data import DataLoader

        from gait_analysis import restoration_training
        from gait_analysis.reds import RedsVideos
        from gait_analysis.restoration_data import RestorationSamples, SampleConfig, StepOrder
        from gait_analysis.restoration_net import save_network
        from gait_analysis.restoration_training import Training, TrainingConfig
    except ModuleNotFoundError as exc:
        parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group flow")
    if not args.reds_zip.is_file():
        parser.error(f"找不到檔案：{args.reds_zip}")
    if args.save_every < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("--save-every 與 --stop-after 必須大於 0")
    if (args.out_dir / "training.json").is_file():
        print("這個資料夾的訓練已經完成")
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("沒有可用的顯示卡")
    try:
        config = TrainingConfig(
            steps=args.steps,
            motion_weight=args.motion_weight,
            seed=args.seed,
            samples=SampleConfig(crop_px=args.crop_px, seed=args.seed),
        )
        videos = RedsVideos(args.reds_zip, videos=args.videos)
        motion = None
        if config.motion_weight > 0.0:
            motion = restoration_training.load_motion_estimator(
                args.repo_root / "data" / "derived" / "models",
                device=args.device,
                updates=config.motion_updates,
            )
        training = Training(config, device=args.device, motion=motion)
    except (StageError, ValueError) as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "training.manifest.json"
    manifest = new_run_manifest(
        config={
            "training": asdict(config),
            "videos": videos.fingerprints,
            "motion_weights_sha256": motion and restoration_training.RAFT_SMALL.sha256,
            "device": args.device,
        },
        input_paths=[args.reds_zip],
        seed=config.seed,
        repo_root=args.repo_root,
        ignore_paths=[args.out_dir],
        notes={
            "stage": "train_restoration",
            "dataset": "REDS, CC BY 4.0",
            "participant_data_used": False,
        },
    )
    manifest.packages.update(package_versions(("torch", "torchvision", "opencv-python-headless")))
    # 接續時程式版本、設定、影片與裝置都必須和存檔相同，否則權重會混合兩種訓練。
    source = {
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
    }
    checkpoint = args.out_dir / CHECKPOINT
    log: list[dict] = []
    run_ids = [manifest.run_id]
    if checkpoint.is_file():
        try:
            saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
            if saved["source"] != source:
                parser.error("存檔來自不同的程式版本或設定，不能接續")
            training.resume(saved["training"])
        except (StageError, OSError, KeyError, RuntimeError, UnpicklingError) as exc:
            parser.error(f"無法接續 {checkpoint.name}：{exc}")
        log, run_ids = saved["log"], [*saved["run_ids"], manifest.run_id]
    manifest.notes["run_ids"] = run_ids
    manifest.write(manifest_path)

    def save() -> None:
        """先寫暫存檔再換名，中斷時不會留下壞掉的存檔。"""

        partial = checkpoint.with_suffix(".partial")
        state = {"training": training.state(), "source": source, "log": log, "run_ids": run_ids}
        torch.save(state, partial)
        partial.replace(checkpoint)

    stop = min(config.steps, args.stop_after or config.steps)
    per_step = config.sequences_per_step
    loader = DataLoader(
        RestorationSamples(videos, config.samples),
        batch_size=per_step,
        sampler=StepOrder(training.step * per_step, stop * per_step),
        num_workers=args.workers,
        multiprocessing_context="spawn" if args.workers else None,
        pin_memory=args.device == "cuda",
    )
    started, first_step = time.perf_counter(), training.step
    recent = []
    try:
        for loss in training.run(loader):
            recent.append(loss)
            if loss.step % args.save_every == 0 or loss.step == stop:
                elapsed = time.perf_counter() - started
                log.append(
                    {
                        **_summary(recent, config.gradient_limit),
                        "skipped_updates": training.skipped_updates,
                        "steps_per_s": (loss.step - first_step) / elapsed,
                    }
                )
                recent = []
                save()
                print(json.dumps(log[-1]), flush=True)
    except StageError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    if training.step < config.steps:
        return 0

    network_path = args.out_dir / NETWORK
    save_network(network_path, training.network, config.network)
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "n_parameters": sum(p.numel() for p in training.network.parameters()),
        "n_videos": len(videos.names),
        "log": log,
    }
    out = args.out_dir / "training.json"
    write_json_atomic(out, payload)
    for path in (network_path, out):
        manifest.record_output(path, display_path=display_path(path, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    return 0


def _summary(steps: list[StepLoss], gradient_limit: float) -> dict[str, Any]:
    """一段步數的平均；沒有更新的步不列入。各種劣化分開列，才看得出有沒有哪一種學不起來。"""

    used = [one for one in steps if one.updated]
    by_kind: dict[str, list[float]] = {}
    for one in used:
        for kind, error in one.image_by_kind.items():
            by_kind.setdefault(kind, []).append(error)
    motion_px = [one.motion_px for one in used if one.motion_px is not None]
    return {
        "step": steps[-1].step,
        "image_loss": fmean(one.image for one in used) if used else None,
        "image_loss_by_kind": {kind: fmean(own) for kind, own in sorted(by_kind.items())},
        "motion_loss_px": fmean(motion_px) if motion_px else None,
        "log_gain_loss": fmean(one.log_gain for one in used) if used else None,
        "gradient_norm": fmean(one.gradient_norm for one in used) if used else None,
        "clipped_frac": fmean(one.gradient_norm > gradient_limit for one in used) if used else None,
    }


if __name__ == "__main__":
    sys.exit(main())
