from __future__ import annotations

import re
from pathlib import Path

import pytest

from gait_analysis.bibliography import (
    CORE_REFERENCES,
    FULL_REFERENCES,
    Reference,
    deck_reference_list,
    full_reference_list,
)

REQUIRED_KEYS = {
    "mehdizadeh2021",
    "mehdizadeh2022",
    "ng2020",
    "zafra2025",
    "cao2021",
    "fang2023",
    "stenum2021",
    "iskakov2019",
    "regev2026",
    "donahue2026",
    "cotton2025",
    "pace2026",
    "li2027",
    "geifman2019",
    "angelopoulos2021",
}
INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?:RQ[1-4]|[PLBTG]\d|B[1-6])(?![A-Za-z0-9])")
BANNED_OVERCLAIMS = ("首創", "第一個", "據我們所知", "率先", "前所未有")


def test_full_bibliography_has_unique_verified_entries() -> None:
    keys = [reference.key for reference in FULL_REFERENCES]
    assert len(keys) == len(set(keys))
    assert set(keys) >= REQUIRED_KEYS
    identifiers = [
        reference.doi or reference.arxiv or reference.url for reference in FULL_REFERENCES
    ]
    assert all(identifiers)
    assert len(identifiers) == len(set(identifiers))

    for reference in FULL_REFERENCES:
        assert reference.authors, reference.key
        assert reference.title.strip(), reference.key
        assert 1900 <= reference.year <= 2100, reference.key
        assert reference.doi or reference.arxiv or reference.url, reference.key
        if reference.doi:
            assert reference.doi.startswith("10."), reference.key
        if reference.arxiv:
            assert re.fullmatch(r"\d{4}\.\d{4,5}", reference.arxiv), reference.key
        if reference.url:
            assert reference.url.startswith(("https://", "http://")), reference.key


def test_new_recent_references_carry_the_checked_identifier() -> None:
    expected = {
        "mehdizadeh2021": "10.1186/s12984-021-00933-0",
        "mehdizadeh2022": "10.1038/s41597-022-01495-z",
        "ng2020": "10.1109/JTEHM.2020.2998326",
        "zafra2025": "10.1038/s41597-024-04327-4",
        "iskakov2019": "10.1109/ICCV.2019.00781",
        "regev2026": "2610.39704",
        "donahue2026": "10.1109/TBME.2026.3691128",
        "cotton2025": "10.1109/EMBC58623.2025.11253412",
        "pace2026": "2603.26844",
        "li2027": "10.1016/j.imavis.2026.106324",
        "geifman2019": "https://proceedings.mlr.press/v97/geifman19a.html",
    }
    by_key = {reference.key: reference for reference in FULL_REFERENCES}
    for key, identifier in expected.items():
        reference = by_key[key]
        assert identifier in {reference.doi, reference.arxiv, reference.url}, key


def test_every_ieee_entry_has_the_required_elements() -> None:
    entries = full_reference_list()
    assert len(entries) == len(FULL_REFERENCES)

    for number, (reference, entry) in enumerate(
        zip(FULL_REFERENCES, entries, strict=True), start=1
    ):
        assert entry.startswith(f"[{number}] "), reference.key
        assert reference.title in entry, reference.key
        assert str(reference.year) in entry, reference.key
        for author in reference.authors:
            assert author in entry, reference.key
        assert reference.doi or reference.arxiv or reference.url
        if reference.doi:
            assert f"doi: {reference.doi}" in entry, reference.key
        if reference.arxiv:
            assert f"arXiv:{reference.arxiv}" in entry, reference.key
        if reference.url:
            assert reference.url in entry, reference.key

        if reference.kind == "journal":
            assert reference.venue and reference.venue in entry, reference.key
            assert f"vol. {reference.volume}" in entry, reference.key
            if reference.issue:
                assert f"no. {reference.issue}" in entry, reference.key
            if reference.pages:
                assert reference.pages in entry, reference.key
            if reference.article_number:
                assert f"Art. no. {reference.article_number}" in entry, reference.key
            assert "doi:" in entry or "Available:" in entry, reference.key
        elif reference.kind == "conference":
            assert reference.venue and reference.venue in entry, reference.key
            assert reference.pages and reference.pages in entry, reference.key
            assert "doi:" in entry or "arXiv:" in entry or "Available:" in entry, reference.key
        elif reference.kind == "preprint":
            assert f"arXiv:{reference.arxiv}" in entry, reference.key
            assert reference.url and reference.url in entry, reference.key
        elif reference.kind == "book":
            assert reference.publisher and reference.publisher in entry, reference.key
            assert "doi:" in entry or "Available:" in entry, reference.key
        elif reference.kind == "software":
            assert reference.url and reference.url in entry, reference.key


def test_deck_list_is_core_subset_shared_with_full_list() -> None:
    deck = deck_reference_list()
    full = full_reference_list()

    assert 12 <= len(CORE_REFERENCES) <= 15
    assert len(deck) == len(CORE_REFERENCES)
    assert len(full) == len(FULL_REFERENCES)
    assert full[: len(deck)] == deck
    assert [reference.key for reference in FULL_REFERENCES[: len(CORE_REFERENCES)]] == [
        reference.key for reference in CORE_REFERENCES
    ]

    for entry in deck:
        assert not INTERNAL_CODE_RE.search(entry), entry


def test_verification_record_and_readme_share_the_full_bibliography() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    record = (repo_root / "docs" / "references-verification.md").read_text(encoding="utf-8")

    for entry in full_reference_list():
        assert entry in readme
    for reference in FULL_REFERENCES:
        assert reference.key in record
        identifier = (
            f"doi:{reference.doi}"
            if reference.doi
            else f"arXiv:{reference.arxiv}"
            if reference.arxiv
            else reference.url
        )
        assert identifier and identifier in record


def test_bibliography_has_no_overclaiming_wording() -> None:
    text = "\n".join(full_reference_list() + deck_reference_list())
    for phrase in BANNED_OVERCLAIMS:
        assert phrase not in text


def test_reference_validation_rejects_incomplete_or_unverified_entries() -> None:
    with pytest.raises(ValueError, match="DOI, arXiv identifier, or URL"):
        Reference(
            key="missingidentifier",
            kind="journal",
            authors=("A. Author",),
            title="Title",
            venue="Journal",
            volume="1",
            pages="1–2",
            year=2020,
        )
    with pytest.raises(ValueError, match="author"):
        Reference(
            key="noauthors",
            kind="book",
            authors=(),
            title="Title",
            publisher="Press",
            year=2020,
            doi="10.1000/example",
        )
    with pytest.raises(ValueError, match="malformed DOI"):
        Reference(
            key="baddoi",
            kind="journal",
            authors=("A. Author",),
            title="Title",
            venue="Journal",
            volume="1",
            pages="1–2",
            year=2020,
            doi="https://example.org/not-a-doi",
        )
    with pytest.raises(ValueError, match="article number"):
        Reference(
            key="nopages",
            kind="journal",
            authors=("A. Author",),
            title="Title",
            venue="Journal",
            volume="1",
            year=2020,
            doi="10.1000/example",
        )
    with pytest.raises(ValueError, match="arXiv identifier"):
        Reference(
            key="badarxiv",
            kind="preprint",
            authors=("A. Author",),
            title="Title",
            year=2020,
            arxiv="not-an-id",
            url="https://arxiv.org/abs/not-an-id",
        )
