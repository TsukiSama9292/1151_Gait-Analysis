from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from health_gait_fixtures import build_health_gait_tree, clean_git_repo, write_health_gait_metadata

from gait_analysis.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_health_gait_appendix",
    REPO_ROOT / "scripts" / "run_health_gait_appendix.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_health_gait_appendix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = run_health_gait_appendix
_SPEC.loader.exec_module(run_health_gait_appendix)

PARTICIPANTS = {
    "PA001": (25.0, 0),
    "PA002": (45.0, 1),
    "PA003": (65.0, 0),
    "PA004": (85.0, 1),
}


def test_frozen_design_matches_the_documented_production_values() -> None:
    assert (
        run_health_gait_appendix.DesignSpec(
            limit=200,
            expected_clips=200,
            expected_participants=29,
            expected_participant_speed=57,
            expected_usable=41,
            prefix_first="PA000/FGS/WJ_1_AlphaPose.json",
            prefix_last="PA028/FGS/WoJ_2_AlphaPose.json",
        )
        == run_health_gait_appendix.FROZEN_DESIGN
    )


def test_pinned_config_field_allowlists_match_the_frozen_configs() -> None:
    assert (
        frozenset(run_health_gait_appendix.FROZEN_PREPROCESS.__dataclass_fields__)
        == run_health_gait_appendix.PINNED_PREPROCESS_FIELDS
    )
    assert (
        frozenset(run_health_gait_appendix.FROZEN_EVENTS.__dataclass_fields__)
        == run_health_gait_appendix.PINNED_EVENT_FIELDS
    )


def _tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    pose_root = build_health_gait_tree(tmp_path / "pose", PARTICIPANTS)
    metadata_dir = write_health_gait_metadata(tmp_path / "metadata", PARTICIPANTS)
    repo = clean_git_repo(tmp_path / "repo")
    return pose_root, metadata_dir, repo


def _prefix(pose_root: Path, limit: int) -> tuple[str, str]:
    paths = sorted(pose_root.glob("PA*/*/*.json"))[:limit]
    return str(paths[0].relative_to(pose_root)), str(paths[-1].relative_to(pose_root))


def _run(
    tmp_path: Path,
    monkeypatch,
    *,
    expected_clips: int = 16,
    expected_participants: int = 4,
    expected_participant_speed: int = 8,
    expected_usable: int = 8,
    dirty: bool = False,
    freeze: bool = True,
) -> tuple[dict, dict, Path]:
    pose_root, metadata_dir, repo = _tree(tmp_path)
    if dirty:
        (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    if freeze:
        prefix_first, prefix_last = _prefix(pose_root, 16)
        monkeypatch.setattr(
            run_health_gait_appendix,
            "FROZEN_DESIGN",
            run_health_gait_appendix.DesignSpec(
                limit=16,
                expected_clips=expected_clips,
                expected_participants=expected_participants,
                expected_participant_speed=expected_participant_speed,
                expected_usable=expected_usable,
                prefix_first=prefix_first,
                prefix_last=prefix_last,
            ),
        )
    out = repo / "results" / "health_gait_appendix.json"
    doc = repo / "docs" / "health-gait-appendix.md"
    arguments = [
        "--pose-root",
        str(pose_root),
        "--metadata-dir",
        str(metadata_dir),
        "--repo-root",
        str(repo),
        "--out",
        str(out),
        "--doc",
        str(doc),
        "--limit",
        "16",
        "--expected-clips",
        str(expected_clips),
        "--expected-participants",
        str(expected_participants),
        "--expected-participant-speed",
        str(expected_participant_speed),
        "--expected-usable",
        str(expected_usable),
        "--bootstrap-samples",
        "200",
    ]
    assert run_health_gait_appendix.main(arguments) == 0
    canonical = freeze and not dirty and expected_clips == 16
    target = out if canonical else out.with_name("health_gait_appendix.failed.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    manifest = json.loads(target.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    return payload, manifest, target


def test_committed_health_gait_appendix_is_canonical() -> None:
    artifact = REPO_ROOT / "results" / "health_gait_appendix.json"
    manifest_path = REPO_ROOT / "results" / "health_gait_appendix.manifest.json"
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["n_clips"] == 200
    assert payload["n_participants"] == 29
    assert payload["n_participant_speed"] == 57
    assert payload["n_usable_participant_speed"] == 41
    assert payload["run_id"] == manifest["run_id"]
    assert payload["config_sha256"] == manifest["config_sha256"]
    outputs = {row["path"]: row for row in manifest["outputs"]}
    assert outputs["results/health_gait_appendix.json"]["sha256"] == sha256_file(artifact)
    assert (REPO_ROOT / "docs" / "health-gait-appendix.md").is_file()


def test_clean_design_complete_synthetic_run_is_canonical(tmp_path: Path, monkeypatch) -> None:
    payload, manifest, target = _run(tmp_path, monkeypatch)

    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["design"]["checks"]["frozen_design"] is True
    assert payload["n_clips"] == 16
    assert payload["n_participants"] == 4
    assert payload["n_participant_speed"] == 8
    assert payload["n_usable_participant_speed"] == 8
    assert payload["metrics"]["overall"]["n"] == 8
    assert payload["metrics"]["by_speed"]["UGS"]["n"] == 4
    assert payload["metrics"]["by_speed"]["FGS"]["n"] == 4
    assert payload["limitations"]["single_model"] is True
    assert payload["limitations"]["effective_sample_size"] == 1.0
    assert payload["limitations"]["fusion_executed"] is False
    assert payload["limitations"]["common_mode_executed"] is False
    assert payload["limitations"]["answers_rq4"] is False
    assert payload["limitations"]["l4_evidence"] is False
    assert payload["appendix"]["kind"] == "single_model_portability"
    assert payload["appendix"]["model"] == "AlphaPose"
    assert payload["confounds"]["age"]["under_40_units"] == 2
    assert payload["confounds"]["age"]["n_usable_units"] == 8
    assert payload["confounds"]["clip_length_s"]["min"] == 20.0
    for forbidden in (
        "folds",
        "t1",
        "t2",
        "overall_external_status",
        "dataset_estimation",
    ):
        assert forbidden not in payload
    assert target.name == "health_gait_appendix.json"
    assert (target.parent / "health_gait_appendix.participant_speed.csv").is_file()
    assert (tmp_path / "repo" / "docs" / "health-gait-appendix.md").is_file()

    table = (target.parent / "health_gait_appendix.participant_speed.csv").read_text(
        encoding="utf-8"
    )
    assert "run_id" in table.splitlines()[0]
    assert "calibration_status" in table.splitlines()[0]

    doc = (tmp_path / "repo" / "docs" / "health-gait-appendix.md").read_text(encoding="utf-8")
    assert "## 覆蓋率與資料品質" in doc
    assert "## Provenance" in doc
    assert "不能說這是 external validation 或臨床驗證" in doc

    assert manifest["run_id"] == payload["run_id"]
    assert manifest["git_commit"] == payload["git_commit"]
    assert manifest["git_dirty"] is False
    assert manifest["config_sha256"] == payload["config_sha256"]
    assert manifest["finished_at_utc"] is not None
    assert manifest["notes"]["stage"] == "health_gait_appendix"
    assert manifest["notes"]["design"]["expected_clips"] == 16
    assert len(manifest["inputs"]) == 2
    assert any(
        row["path"].endswith("health_gait_appendix.pose_manifest.json")
        for row in manifest["outputs"]
    )
    assert len(manifest["outputs"]) == 4

    pose_manifest = json.loads(
        (target.parent / "health_gait_appendix.pose_manifest.json").read_text(encoding="utf-8")
    )
    assert not Path(pose_manifest["pose_root"]).is_absolute()
    assert pose_manifest["n_files"] == 16


def test_dirty_tree_writes_a_failed_debug_artefact(tmp_path: Path, monkeypatch) -> None:
    payload, manifest, target = _run(tmp_path, monkeypatch, dirty=True)

    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["complete"] is True
    assert target.name == "health_gait_appendix.failed.json"
    assert manifest["git_dirty"] is True
    assert not (target.parent / "health_gait_appendix.json").exists()
    assert not (tmp_path / "repo" / "docs" / "health-gait-appendix.md").exists()


def test_design_mismatch_fails_closed(tmp_path: Path, monkeypatch) -> None:
    payload, _manifest, target = _run(tmp_path, monkeypatch, expected_clips=99)

    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["complete"] is False
    assert payload["design"]["checks"]["clips_complete"] is False
    assert target.name == "health_gait_appendix.failed.json"
    assert not (tmp_path / "repo" / "docs" / "health-gait-appendix.md").exists()


def test_non_frozen_design_cannot_be_canonical(tmp_path: Path, monkeypatch) -> None:
    payload, _manifest, target = _run(tmp_path, monkeypatch, freeze=False)

    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["checks"]["frozen_design"] is False
    assert payload["design"]["complete"] is False
    assert target.name == "health_gait_appendix.failed.json"
