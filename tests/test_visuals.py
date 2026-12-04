"""Tests for the visual asset registry and its QA gates."""

from __future__ import annotations

import copy
import json
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from pathlib import Path

import pytest

from gait_analysis.errors import StageError
from gait_analysis.manifest import RunManifest
from gait_analysis.report import report_from_payload
from gait_analysis.visuals import (
    _CSV_COLUMNS,
    _CSV_ROWS,
    _manifest_schema_lines,
    _png_size,
    _render_four_layer,
    _sha256,
    build_visual_assets,
    synthetic_skeleton_fixture,
    validate_visual_registry,
    visual_registry_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "deck_numbers.json"
RELIABILITY_PATH = REPO_ROOT / "results" / "reliability.json"
SECTIONS = (
    "purpose",
    "motivation",
    "methods",
    "results",
    "limitations",
    "conclusion",
    "references",
)
EXTRA_VISUAL_IDS = {
    "folder_tree",
    "cover_camera_view",
    # The deck's canonical layout uses this ranking panel even though the
    # legacy report sections do not reference it directly.
    "reliability_ranking",
}
REQUIRED_A_VISUALS = {
    "mae_dot_plot",
    "per_subject_errors",
    "bland_altman",
    "calibration_bins",
    "reliability_ranking",
    "coverage_curve",
    "stress_family_plot",
    "window_curve",
    "agreement_scatter",
    "transport_dumbbell",
    "dataset_readiness_matrix",
}
REQUIRED_B_VISUALS = {"folder_tree", "csv_schema", "manifest_schema"}
REQUIRED_C_VISUALS = {"synthetic_skeleton"}


def _asset_root(tmp_path: Path) -> Path:
    return tmp_path / "visuals"


def _make_png(tmp_path: Path) -> Path:
    path = _asset_root(tmp_path) / "panel.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_four_layer(path)
    return path


def _asset(tmp_path: Path, section: str) -> dict[str, object]:
    path = _make_png(tmp_path)
    return {
        "id": f"asset_{section}",
        "section": section,
        "type": "data_structure" if section != "results" else "data_chart",
        "source": "results/deck_numbers.json#test",
        "license": "repo-internal",
        "sha256": _sha256(path),
        "alt_text": "A test visual with a specific trend and a key number.",
        "synthetic": False,
        "path": str(path.relative_to(tmp_path)),
        "caption": "Test caption",
        "n": 3 if section == "results" else None,
        "units": "steps/min" if section == "results" else None,
        "takeaway": "Test takeaway" if section == "results" else None,
        "width_px": _png_size(path)[0],
        "height_px": _png_size(path)[1],
        "contains_identifiable_media": False,
    }


def _payload(tmp_path: Path) -> dict[str, object]:
    report = tmp_path / "deck_numbers.json"
    if not report.exists():
        report.write_text("{}\n", encoding="utf-8")
    return {
        "visuals_git_commit": "a" * 40,
        "visuals_git_dirty": False,
        "uv_lock_sha256": "c" * 64,
        "source_report_run_id": "run-visuals",
        "source_report_git_commit": "d" * 40,
        "generated_at_utc": "2026-12-04T00:00:00+00:00",
        "source_report_sha256": _sha256(report),
        "source_report_path": "deck_numbers.json",
        "assets": [_asset(tmp_path, section) for section in SECTIONS],
    }


def _validate(payload: dict[str, object], tmp_path: Path, **kwargs: object) -> None:
    validate_visual_registry(
        payload,
        repo_root=tmp_path,
        asset_root=_asset_root(tmp_path),
        **kwargs,
    )


def test_valid_registry_covers_every_content_section(tmp_path: Path) -> None:
    _validate(
        _payload(tmp_path),
        tmp_path,
        expected_source_run_id="run-visuals",
        expected_source_report_sha256=_sha256(tmp_path / "deck_numbers.json"),
    )


def test_registry_requires_every_content_section(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"] = [
        asset
        for asset in payload["assets"]
        if asset["section"] != "conclusion"  # type: ignore[index]
    ]

    with pytest.raises(StageError, match="content sections without a visual: conclusion"):
        _validate(payload, tmp_path)


def test_registry_rejects_dirty_run(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["visuals_git_dirty"] = True

    with pytest.raises(StageError, match="dirty tree"):
        _validate(payload, tmp_path)


def test_registry_rejects_wrong_run_id(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="run_id does not match"):
        _validate(payload, tmp_path, expected_source_run_id="other-run")


def test_registry_rejects_wrong_source_report_hash(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="source report hash does not match"):
        _validate(payload, tmp_path, expected_source_report_sha256="e" * 64)


def test_registry_verifies_recorded_source_report(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    report = tmp_path / "deck_numbers.json"

    _validate(payload, tmp_path, expected_source_report_path=report)

    payload["source_report_sha256"] = "f" * 64
    with pytest.raises(StageError, match="source report hash does not match the recorded file"):
        _validate(payload, tmp_path, expected_source_report_path=report)


def test_registry_rejects_missing_or_mismatched_source_report_path(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    report = tmp_path / "deck_numbers.json"

    del payload["source_report_path"]
    with pytest.raises(StageError, match="missing source_report_path"):
        _validate(payload, tmp_path, expected_source_report_path=report)

    payload["source_report_path"] = "../outside.json"
    with pytest.raises(StageError, match="source report path is outside the repository"):
        _validate(payload, tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("alt_text", " ", "non-string or empty alt_text"),
        ("license", "unknown", "unknown license"),
        ("contains_identifiable_media", True, "identifiable media"),
        ("source", "", "non-string or empty source"),
        ("source", None, "non-string or empty source"),
        ("caption", None, "non-string or empty caption"),
        ("id", None, "non-string or empty id"),
    ),
)
def test_registry_rejects_unsafe_or_untraceable_assets(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0][field] = value  # type: ignore[index]

    with pytest.raises(StageError, match=message):
        _validate(payload, tmp_path)


def test_registry_rejects_missing_file(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["path"] = "visuals/missing.png"  # type: ignore[index]

    with pytest.raises(StageError, match="file is missing"):
        _validate(payload, tmp_path)


def test_registry_rejects_path_outside_repository(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["path"] = str(tmp_path.parent / "outside.png")  # type: ignore[index]

    with pytest.raises(StageError, match="outside the repository"):
        _validate(payload, tmp_path)


def test_registry_rejects_path_outside_asset_root(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    other = tmp_path / "other.png"
    _render_four_layer(other)
    payload["assets"][0]["path"] = "other.png"  # type: ignore[index]

    with pytest.raises(StageError, match="outside the asset output directory"):
        _validate(payload, tmp_path)


def test_registry_rejects_asset_under_data_directory(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    data_png = tmp_path / "data" / "panel.png"
    data_png.parent.mkdir(parents=True, exist_ok=True)
    _render_four_layer(data_png)
    payload["assets"][0]["path"] = "data/panel.png"  # type: ignore[index]
    payload["assets"][0]["sha256"] = _sha256(data_png)  # type: ignore[index]
    payload["assets"][0]["width_px"] = _png_size(data_png)[0]  # type: ignore[index]
    payload["assets"][0]["height_px"] = _png_size(data_png)[1]  # type: ignore[index]

    with pytest.raises(StageError, match="sensitive data directory"):
        validate_visual_registry(
            payload,
            repo_root=tmp_path,
            asset_root=tmp_path,
        )


def test_registry_rejects_stale_hash(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["sha256"] = "0" * 64  # type: ignore[index]

    with pytest.raises(StageError, match="stale SHA256"):
        _validate(payload, tmp_path)


def test_registry_rejects_stale_dimensions(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["width_px"] = 1  # type: ignore[index]

    with pytest.raises(StageError, match="stale dimensions"):
        _validate(payload, tmp_path)


def test_registry_rejects_unknown_report_visual_ids(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="unknown visual assets: missing_chart"):
        _validate(payload, tmp_path, expected_visual_ids=("missing_chart",))


def test_registry_rejects_visual_in_wrong_section(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="is in section results"):
        _validate(
            payload,
            tmp_path,
            expected_visual_sections={"asset_results": ("motivation",)},
        )


def test_data_chart_requires_n_units_and_takeaway(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    results = next(asset for asset in payload["assets"] if asset["section"] == "results")  # type: ignore[index]
    results["units"] = None

    with pytest.raises(StageError, match="no units"):
        _validate(payload, tmp_path)


def test_schematic_must_not_claim_a_sample_size(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    schematic = next(asset for asset in payload["assets"] if asset["section"] == "methods")  # type: ignore[index]
    schematic["n"] = 4
    schematic["units"] = "items"

    with pytest.raises(StageError, match="must not claim a sample size"):
        _validate(payload, tmp_path)


def test_synthetic_asset_must_be_marked_illustrative(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["synthetic"] = True  # type: ignore[index]

    with pytest.raises(StageError, match="not marked illustrative"):
        _validate(payload, tmp_path)


def test_registry_payload_is_json_serializable(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    encoded = json.dumps(payload)
    restored = json.loads(encoded)

    _validate(restored, tmp_path)
    assert restored == payload


def test_png_size_reads_rendered_figure(tmp_path: Path) -> None:
    path = _make_png(tmp_path)

    assert _png_size(path) == (2000, 1125)


def test_synthetic_skeleton_fixture_is_deterministic_and_distinct() -> None:
    phases = [synthetic_skeleton_fixture(index) for index in (0, 1, 2)]

    assert all(phase.shape == (14, 2) for phase in phases)
    assert (phases[0] == synthetic_skeleton_fixture(0)).all()
    assert not (phases[0] == phases[1]).all()
    assert not (phases[1] == phases[2]).all()
    assert not (phases[0] == phases[2]).all()


def test_synthetic_skeleton_fixture_rejects_unknown_phase() -> None:
    with pytest.raises(StageError, match="phase must be 0, 1, or 2"):
        synthetic_skeleton_fixture(3)


def test_payload_copy_is_not_mutated_by_validation(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    original = copy.deepcopy(payload)

    _validate(payload, tmp_path)

    assert payload == original


def test_csv_figure_and_alt_share_one_schema() -> None:
    assert len(_CSV_COLUMNS) == 10
    assert len(_CSV_ROWS) == 5
    assert all(len(row.split(", ")) == len(_CSV_COLUMNS) for row in _CSV_ROWS)


def test_manifest_schema_covers_every_run_manifest_field() -> None:
    lines = "\n".join(_manifest_schema_lines())

    for field in dataclass_fields(RunManifest):
        assert f'"{field.name}"' in lines


def _report_payload() -> dict:
    """Load the canonical report payload, completing legacy reliability rows.

    ``results/deck_numbers.json`` predates the per-prediction reliability
    points. The strict decoder requires them, so the test fixture fills them
    from the canonical ``reliability.json`` artifact without weakening the
    production decoder.
    """

    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    reliability = payload["reliability"]
    if "points" in reliability:
        return payload
    source = reliability["source"]
    rows = json.loads(RELIABILITY_PATH.read_text(encoding="utf-8"))["predictions"]
    reliability["points"] = [
        {
            "clip_key": row["clip_key"],
            "participant_id": row["participant_id"],
            "model": row["model"],
            "sigma_hat_steps_min": row["sigma_hat_steps_min"],
            "abs_error_steps_min": row["abs_error_steps_min"],
            "source": {
                **source,
                "field_path": f"predictions[{index}]",
                "derivation": "filled from results/reliability.json for tests",
            },
        }
        for index, row in enumerate(rows)
    ]
    return payload


def _write_report(path: Path) -> dict:
    payload = _report_payload()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def test_build_visual_assets_renders_every_report_visual(tmp_path: Path) -> None:
    report_path = tmp_path / "results" / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    out_dir = tmp_path / "visuals"

    registry = build_visual_assets(
        report,
        out_dir=out_dir,
        repo_root=tmp_path,
        generated_at_utc="2026-12-04T00:00:00+00:00",
        source_report_sha256=_sha256(report_path),
        source_report_path=report_path,
        visuals_git_commit="a" * 40,
        visuals_git_dirty=False,
        uv_lock_sha256="c" * 64,
    )

    registry_payload = visual_registry_to_payload(registry)
    referenced = {visual_id for section in report.sections for visual_id in section.visual_ids}
    validate_visual_registry(
        registry_payload,
        repo_root=tmp_path,
        asset_root=out_dir,
        expected_source_run_id=report.provenance.run_id,
        expected_source_report_sha256=_sha256(report_path),
        expected_source_report_path=report_path,
        expected_visual_ids=tuple(referenced),
        expected_visual_sections={
            visual_id: tuple(
                section.name for section in report.sections if visual_id in section.visual_ids
            )
            for visual_id in referenced
        },
    )
    registered = {asset.id for asset in registry.assets}
    assert referenced <= registered
    assert registered >= REQUIRED_A_VISUALS
    assert registered >= REQUIRED_B_VISUALS
    assert registered >= REQUIRED_C_VISUALS
    assert registered == referenced | EXTRA_VISUAL_IDS
    assert {asset.section for asset in registry.assets} == set(SECTIONS) | {"cover"}
    for asset in registry.assets:
        if asset.type == "data_chart":
            assert abs(asset.width_px / asset.height_px - 16 / 9) < 0.01, asset.id
        else:
            assert asset.n is None and asset.units is None, asset.id
    ranking = next(asset for asset in registry.assets if asset.id == "reliability_ranking")
    assert ranking.type == "data_chart"
    assert ranking.n == len(report.reliability.points)
    assert ranking.n == report.reliability.n_predictions


def test_build_visual_assets_rejects_dirty_report(tmp_path: Path) -> None:
    report_path = tmp_path / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    dirty = replace(report, provenance=replace(report.provenance, git_dirty=True))

    with pytest.raises(StageError, match="dirty report run"):
        build_visual_assets(
            dirty,
            out_dir=tmp_path / "visuals",
            repo_root=tmp_path,
            generated_at_utc="2026-12-04T00:00:00+00:00",
            source_report_sha256=_sha256(report_path),
            source_report_path=report_path,
            visuals_git_commit="a" * 40,
            visuals_git_dirty=False,
            uv_lock_sha256="c" * 64,
        )


def test_build_visual_assets_rejects_non_canonical_report(tmp_path: Path) -> None:
    report_path = tmp_path / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    exploratory = replace(
        report,
        provenance=replace(report.provenance, artifact_role="failed_debug"),
    )

    with pytest.raises(StageError, match="canonical report run"):
        build_visual_assets(
            exploratory,
            out_dir=tmp_path / "visuals",
            repo_root=tmp_path,
            generated_at_utc="2026-12-04T00:00:00+00:00",
            source_report_sha256=_sha256(report_path),
            source_report_path=report_path,
            visuals_git_commit="a" * 40,
            visuals_git_dirty=False,
            uv_lock_sha256="c" * 64,
        )
