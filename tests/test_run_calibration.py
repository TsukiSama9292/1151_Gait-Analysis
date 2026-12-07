from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
_SPEC = importlib.util.spec_from_file_location(
    "run_calibration",
    REPO_ROOT / "scripts" / "run_calibration.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_calibration = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_calibration)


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
    """Rewrite a copied payload and keep its manifest output hash consistent.

    Negative tests must reach the guard they name; an unrecorded hash would stop
    them earlier with a generic provenance failure.
    """

    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / f"{name}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    updated = False
    for output in manifest.get("outputs", []):
        if str(output.get("path", "")).endswith(f"{name}.json"):
            output["sha256"] = digest
            output["bytes"] = path.stat().st_size
            updated = True
            break
    if not updated:
        raise AssertionError(f"{name} manifest does not record its own output")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def run_main(repo: Path, source_dir: Path, out: Path) -> int:
    return run_calibration.main(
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


def test_main_writes_a_canonical_artefact_on_a_clean_tree(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "calibration.json"

    assert run_main(repo, tmp_path, out) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "calibration.manifest.json").read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["parity"]["match"] is True
    assert payload["primary"]["n_clips"] == 88
    assert payload["primary"]["n_participants"] == 11
    assert payload["sensitivity"]["n_clips"] == 97
    assert payload["sensitivity"]["n_participants"] == 11
    assert payload["primary"]["clip_set"]["n_unique_clips"] == 100
    assert payload["sensitivity"]["clip_set"]["n_unique_clips"] == 100
    assert dict(payload["primary"]["clip_set"]["missing_by_model"]) == {
        "Alphapose": 4,
        "Detectron": 3,
        "OpenPose": 6,
    }
    assert len(payload["primary"]["clip_set"]["excluded"]) == 12
    assert len(payload["sensitivity"]["clip_set"]["excluded"]) == 3
    assert manifest["git_dirty"] is False
    assert manifest["outputs"][0]["path"].endswith("calibration.json")


def test_main_writes_the_risk_conditional_panel(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    out = tmp_path / "calibration.json"

    assert run_main(repo, tmp_path, out) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    risk = payload["risk_conditional"]
    assert payload["risk_conditional_error"] is None
    assert risk["role"] == "secondary_descriptive"
    assert risk["caveat"]
    assert risk["n_participants"] == 11
    assert risk["n_score_clips"] == 97
    assert "88 complete-case clips" in risk["score_clip_set"]
    assert len(risk["risk_scores"]) == 11
    assert risk["low"]["n_participants"] == 5
    assert risk["high"]["n_participants"] == 6
    assert risk["low"]["size_sufficient"] is True
    assert risk["high"]["size_sufficient"] is True
    assert risk["size_gate_passed"] is True
    assert risk["boundary_tie"] is False
    assert set(risk["low"]["participants"]) | set(risk["high"]["participants"]) == {
        row["participant_id"] for row in risk["risk_scores"]
    }

    low_80, low_90 = risk["low"]["targets"]
    assert low_80["coverage_target"] == 0.8
    assert low_80["summary"]["estimable"] is True
    assert low_80["summary"]["hits"] is not None
    assert low_80["n_calibration"] == 4
    assert low_80["quantile_rank"] == 4
    assert low_80["not_estimable_reason"] is None
    assert low_90["coverage_target"] == 0.9
    assert low_90["summary"]["estimable"] is False
    assert low_90["quantile_rank"] is None
    assert "第 5 小" in low_90["not_estimable_reason"]
    assert low_90["intervals"]
    assert all(not row["estimable"] for row in low_90["intervals"])

    high_80, high_90 = risk["high"]["targets"]
    assert high_80["summary"]["estimable"] is True
    assert high_80["n_calibration"] == 5
    assert high_80["quantile_rank"] == 5
    assert high_90["summary"]["estimable"] is False
    assert "第 6 小" in high_90["not_estimable_reason"]


def test_main_records_a_risk_panel_failure_without_losing_the_primary_artefact(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    reliability = json.loads((tmp_path / "reliability.json").read_text(encoding="utf-8"))
    reliability["predictions"].append(
        {
            "clip_key": "P99|top|front|1",
            "participant_id": "P99",
            "model": "Detectron",
            "cadence_steps_min": 100.0,
            "reference_cadence_steps_min": 100.0,
            "sigma_hat_steps_min": 1.0,
        }
    )
    rewrite_payload(tmp_path, "reliability", reliability)
    reliability_sha = hashlib.sha256((tmp_path / "reliability.json").read_bytes()).hexdigest()
    fusion = json.loads((tmp_path / "fusion.json").read_text(encoding="utf-8"))
    fusion["source_reliability"]["sha256"] = reliability_sha
    rewrite_payload(tmp_path, "fusion", fusion)
    fusion_sha = hashlib.sha256((tmp_path / "fusion.json").read_bytes()).hexdigest()
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    internal["source_reliability"]["sha256"] = reliability_sha
    internal["source_fusion"]["sha256"] = fusion_sha
    rewrite_payload(tmp_path, "internal", internal)
    out = tmp_path / "calibration.json"

    assert run_main(repo, tmp_path, out) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "canonical"
    assert payload["design"]["complete"] is True
    assert payload["risk_conditional"] is None
    assert payload["risk_conditional_error"] is not None
    assert "not an expected Detectron clip" in payload["risk_conditional_error"]


def test_main_routes_a_dirty_tree_to_the_failed_artefact(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    copy_sources(tmp_path)
    out = tmp_path / "calibration.json"

    assert run_main(repo, tmp_path, out) == 0

    assert not out.exists()
    failed = tmp_path / "calibration.failed.json"
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["git_dirty"] is True
    assert payload["design"]["complete"] is True
    assert (tmp_path / "calibration.failed.manifest.json").is_file()


def test_main_rejects_a_reliability_hash_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    internal["source_reliability"]["sha256"] = "0" * 64
    rewrite_payload(tmp_path, "internal", internal)

    with pytest.raises(SystemExit):
        run_main(repo, tmp_path, tmp_path / "calibration.json")

    assert "internal artefact was not built from the supplied reliability artefact" in (
        capsys.readouterr().err
    )


def test_main_rejects_a_non_canonical_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    fusion = json.loads((tmp_path / "fusion.json").read_text(encoding="utf-8"))
    fusion["artifact_role"] = "failed_debug"
    rewrite_payload(tmp_path, "fusion", fusion)

    with pytest.raises(SystemExit):
        run_main(repo, tmp_path, tmp_path / "calibration.json")

    assert "fusion artefact role 'failed_debug' is not canonical" in capsys.readouterr().err


def test_main_rejects_an_incomplete_source_design(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)
    internal = json.loads((tmp_path / "internal.json").read_text(encoding="utf-8"))
    internal["design"]["complete"] = False
    rewrite_payload(tmp_path, "internal", internal)

    with pytest.raises(SystemExit):
        run_main(repo, tmp_path, tmp_path / "calibration.json")

    assert "internal artefact is not design-complete" in capsys.readouterr().err


def test_main_rejects_an_unknown_argument(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    copy_sources(tmp_path)

    with pytest.raises(SystemExit):
        run_calibration.main(
            [
                "--internal-results",
                str(tmp_path / "internal.json"),
                "--fusion-results",
                str(tmp_path / "fusion.json"),
                "--reliability-results",
                str(tmp_path / "reliability.json"),
                "--out",
                str(tmp_path / "calibration.json"),
                "--repo-root",
                str(repo),
                "--seed",
                "7",
            ]
        )
