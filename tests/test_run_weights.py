from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from gait_analysis.weights import ReproductionCheck, WeightExplorationConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
_SPEC = importlib.util.spec_from_file_location(
    "run_weights",
    REPO_ROOT / "scripts" / "run_weights.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_weights = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_weights)

FAST = WeightExplorationConfig(
    grid_step_percent=20,
    reference_grid_step_percent=10,
    ga_population=8,
    ga_generations=3,
    ga_seeds=(7, 11),
    budget_population=4,
    budget_generations=2,
    budget_seeds=(7,),
    bootstrap_replicates=200,
)


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=test@example.com", "-c", "user.name=Test", "add", "uv.lock"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        cwd=repo,
        check=True,
    )
    return repo


def copy_sources(tmp_path: Path) -> None:
    for name in ("internal", "fusion", "reliability"):
        shutil.copy(RESULTS / f"{name}.json", tmp_path / f"{name}.json")
        shutil.copy(RESULTS / f"{name}.manifest.json", tmp_path / f"{name}.manifest.json")


def rewrite_payload(tmp_path: Path, name: str, payload: dict) -> None:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / f"{name}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for output in manifest.get("outputs", []):
        if str(output.get("path", "")).endswith(f"{name}.json"):
            output["sha256"] = digest
            output["bytes"] = path.stat().st_size
            break
    else:
        raise AssertionError(f"{name} manifest does not record its own output")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def run_main(repo: Path, source_dir: Path, out: Path) -> int:
    return run_weights.main(
        [
            "--internal-results",
            str(source_dir / "internal.json"),
            "--fusion-results",
            str(source_dir / "fusion.json"),
            "--reliability-results",
            str(source_dir / "reliability.json"),
            "--out",
            str(out),
            "--repo-root",
            str(repo),
        ]
    )


def remove_participant(tmp_path: Path, participant_id: str) -> None:
    """Remove every clip for one participant from fusion and internal metadata."""

    fusion = json.loads((tmp_path / "fusion.json").read_text(encoding="utf-8"))
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    fusion["clips"] = [row for row in fusion["clips"] if row["participant_id"] != participant_id]
    rewrite_payload(tmp_path, "fusion", fusion)
    internal["source_fusion"]["sha256"] = hashlib.sha256(
        (tmp_path / "fusion.json").read_bytes()
    ).hexdigest()
    internal["source_fusion"]["manifest_sha256"] = hashlib.sha256(
        (tmp_path / "fusion.manifest.json").read_bytes()
    ).hexdigest()
    internal["source_fusion"]["run_id"] = fusion["run_id"]
    internal["complete_case_clip_keys"] = [
        key for key in internal["complete_case_clip_keys"] if key.split("|")[0] != participant_id
    ]
    internal["complete_case_participants"] = [
        participant
        for participant in internal["complete_case_participants"]
        if participant != participant_id
    ]
    internal["n_complete_case_clips"] = len(internal["complete_case_clip_keys"])
    internal["n_complete_case_subjects"] = len(internal["complete_case_participants"])
    internal["design"]["observed_complete_case_clips"] = len(internal["complete_case_clip_keys"])
    internal["design"]["observed_participants"] = len(internal["complete_case_participants"])
    internal["design"]["clips_complete"] = False
    internal["design"]["participants_complete"] = False
    internal["design"]["complete"] = False
    rewrite_payload(tmp_path, "internal", internal)


def remove_complete_triplet(tmp_path: Path) -> None:
    """Remove one complete clip from the fusion source and its internal metadata."""

    fusion = json.loads((tmp_path / "fusion.json").read_text(encoding="utf-8"))
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    clip_key = internal["complete_case_clip_keys"][0]
    fusion["clips"] = [row for row in fusion["clips"] if row["clip_key"] != clip_key]
    rewrite_payload(tmp_path, "fusion", fusion)

    internal["source_fusion"]["sha256"] = hashlib.sha256(
        (tmp_path / "fusion.json").read_bytes()
    ).hexdigest()
    internal["source_fusion"]["manifest_sha256"] = hashlib.sha256(
        (tmp_path / "fusion.manifest.json").read_bytes()
    ).hexdigest()
    internal["source_fusion"]["run_id"] = fusion["run_id"]
    internal["complete_case_clip_keys"] = [
        key for key in internal["complete_case_clip_keys"] if key != clip_key
    ]
    internal["n_complete_case_clips"] = len(internal["complete_case_clip_keys"])
    internal["design"]["observed_complete_case_clips"] = len(internal["complete_case_clip_keys"])
    internal["design"]["clips_complete"] = False
    internal["design"]["complete"] = False
    rewrite_payload(tmp_path, "internal", internal)


def test_main_writes_a_canonical_exploratory_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "weights.manifest.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "canonical"
    assert payload["claim_role"] == "exploratory_secondary"
    assert payload["citable"] is True
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["design"]["protocol_complete"] is True
    assert payload["clip_set"]["n_unique_clips"] == 100
    assert payload["clip_set"]["n_complete_triplets"] == 88
    assert payload["clip_set"]["n_participants"] == 11
    assert len(payload["clip_set"]["excluded_clip_keys"]) == 12
    assert len(payload["clip_set"]["excluded_clips"]) == 12
    assert payload["parity"]["match"] is True
    assert payload["grid"]["n_candidates"] == 21
    assert payload["reference_grid"]["n_candidates"] == 66
    assert len(payload["grid"]["folds"]) == 11
    assert len(payload["genetic"]["folds"]) == 11
    assert len(payload["budget_aligned"]["folds"]) == 11
    assert payload["reproduction"]["match"] is True
    assert payload["comparison"]["selected_method"] in ("grid", "ga")
    assert payload["calibration"]["selected_method"] == payload["comparison"]["selected_method"]
    assert set(payload["calibration"]["by_method"]) == {"grid", "ga"}
    assert payload["genetic"]["search_budget"]["evaluations_per_fold"] == 2 * (8 + 3 * (8 - 2))
    assert payload["budget_aligned"]["search_budget"]["evaluations_per_fold"] == 4 + 2 * (4 - 2)
    assert payload["grid"]["search_budget"]["evaluations_per_fold"] == 21
    assert payload["reference_grid"]["search_budget"]["evaluations_per_fold"] == 66
    assert len(payload["grid"]["full_sample_surface"]) == 21
    assert all(
        set(row) == {"weights", "mean_abs_error_steps_min"}
        for row in payload["grid"]["full_sample_surface"]
    )
    per_participant = payload["comparison"]["per_participant_oof_abs_errors_steps_min"]
    assert set(per_participant) == {"Detectron", "grid", "ga", "budget_aligned"}
    assert all(len(errors) == 11 for errors in per_participant.values())
    assert len(payload["comparison"]["selected"]["errors_by_participant"]) == 11
    assert payload["reproduction"]["checked_fold_evaluations"] == 44
    assert payload["reproduction"]["checked_folds_per_method"] == {
        "grid": 11,
        "reference_grid": 11,
        "genetic": 11,
        "budget_aligned": 11,
    }
    assert manifest["outputs"][0]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_default_output_is_the_canonical_weight_artefact() -> None:
    assert run_weights.DEFAULT_OUT.name == "weight_exploration.json"


def test_main_rejects_a_non_canonical_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    fusion = json.loads((tmp_path / "fusion.json").read_text(encoding="utf-8"))
    fusion["artifact_role"] = "failed_debug"
    rewrite_payload(tmp_path, "fusion", fusion)

    with pytest.raises(SystemExit):
        run_main(repo, tmp_path, tmp_path / "weights.json")

    assert "fusion artefact role 'failed_debug' is not canonical" in capsys.readouterr().err


def test_main_rejects_a_reliability_hash_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    internal["source_reliability"]["sha256"] = "0" * 64
    rewrite_payload(tmp_path, "internal", internal)

    with pytest.raises(SystemExit):
        run_main(repo, tmp_path, tmp_path / "weights.json")

    assert "internal artefact was not built from the supplied reliability artefact" in (
        capsys.readouterr().err
    )


def test_main_routes_a_clip_set_design_mismatch_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    internal["complete_case_clip_keys"] = internal["complete_case_clip_keys"][:-1]
    rewrite_payload(tmp_path, "internal", internal)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    payload = json.loads((tmp_path / "weights.failed.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["claim_role"] == "none"
    assert payload["design"]["complete"] is False
    assert payload["design"]["problems"]


def test_main_routes_a_missing_triplet_clip_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    remove_complete_triplet(tmp_path)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    payload = json.loads((tmp_path / "weights.failed.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["claim_role"] == "none"
    assert payload["design"]["complete"] is False
    assert payload["clip_set"]["n_complete_triplets"] == 87
    assert any(
        "complete-case triplet design" in problem for problem in payload["design"]["problems"]
    )
    assert any(
        "Detectron subject estimates disagree" in problem
        for problem in payload["design"]["problems"]
    )


def test_main_routes_a_missing_participant_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    remove_participant(tmp_path, "OAW13")
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    payload = json.loads((tmp_path / "weights.failed.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["claim_role"] == "none"
    assert payload["citable"] is False
    assert payload["clip_set"]["n_participants"] == 10
    assert payload["design"]["complete"] is False
    assert any(
        "cover different participants" in problem for problem in payload["design"]["problems"]
    )
    assert payload["comparison"]["weighted_vs_p2"]["n_participants"] == 10


def test_main_routes_a_reproduction_mismatch_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    original = run_weights.verify_fold_reproduction

    def failing(*args: object, **kwargs: object) -> ReproductionCheck:
        check = original(*args, **kwargs)
        return replace(check, match=False, mismatches=("tampered fold",))

    monkeypatch.setattr(run_weights, "verify_fold_reproduction", failing)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    payload = json.loads((tmp_path / "weights.failed.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["claim_role"] == "none"
    assert payload["reproduction"]["match"] is False


def test_main_records_budget_confounded_in_the_calibration_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    original = run_weights.select_weight_method

    def budget_confounded(*args: object, **kwargs: object):
        selection = original(*args, **kwargs)
        return replace(
            selection,
            selected_method="ga",
            algorithm_claim="budget_confounded",
            note="預算混淆測試",
        )

    monkeypatch.setattr(run_weights, "select_weight_method", budget_confounded)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["calibration"]["budget_confounded"] is True
    assert payload["calibration"]["algorithm_claim"] == "budget_confounded"
    assert "budget_confounded" in payload["calibration"]["note"]


def test_main_routes_a_dirty_run_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    monkeypatch.setattr(run_weights, "FROZEN_PROTOCOL", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    failed = tmp_path / "weights.failed.json"
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["git_dirty"] is True
    assert payload["claim_role"] == "none"
    assert payload["reproduction"]["match"] is True


def test_main_routes_a_non_frozen_protocol_to_the_failed_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_weights, "CONFIG", FAST)
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "weights.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    payload = json.loads((tmp_path / "weights.failed.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["complete"] is True
    assert payload["design"]["protocol_complete"] is False
    assert payload["claim_role"] == "none"
