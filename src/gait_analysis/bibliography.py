"""Verified IEEE bibliography shared by the deck, paper, and README.

Every entry carries the metadata needed for an IEEE reference (authors, title,
venue or publisher, year, and a verified DOI, arXiv identifier, or stable URL).
The per-entry check against Crossref, OpenAlex, arXiv, and publisher pages on
2026-12-16 is recorded in ``docs/references-verification.md``. Entries without a
verified identifier must not be added to the public lists.

``CORE_REFERENCES`` is the 12-15 entry set shown on the deck references slide.
``FULL_REFERENCES`` starts with the same entries, so the slide numbering
(``[1]`` to ``[12]``) stays identical in the paper and README full list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, get_args

ReferenceKind = Literal["journal", "conference", "preprint", "book", "software"]

_KEY_RE = re.compile(r"^[a-z0-9]+$")
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_ARXIV_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})$")
_URL_RE = re.compile(r"^https?://\S+$")
_REFERENCE_KINDS = frozenset(get_args(ReferenceKind))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Reference:
    """One verified bibliographic entry with IEEE required fields."""

    key: str
    kind: ReferenceKind
    authors: tuple[str, ...]
    title: str
    year: int
    venue: str | None = None
    volume: str | None = None
    issue: str | None = None
    pages: str | None = None
    article_number: str | None = None
    publisher: str | None = None
    address: str | None = None
    doi: str | None = None
    arxiv: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        _require(bool(_KEY_RE.fullmatch(self.key)), f"invalid bibliography key {self.key!r}")
        _require(self.kind in _REFERENCE_KINDS, f"{self.key}: unknown kind {self.kind!r}")
        _require(bool(self.authors), f"{self.key}: at least one author is required")
        _require(
            all(isinstance(author, str) and author.strip() for author in self.authors),
            f"{self.key}: author names must be non-empty strings",
        )
        _require(bool(self.title.strip()), f"{self.key}: title is required")
        _require(
            isinstance(self.year, int) and not isinstance(self.year, bool),
            f"{self.key}: year must be an integer",
        )
        _require(1900 <= self.year <= 2100, f"{self.key}: year is outside 1900-2100")
        _require(
            bool(self.doi or self.arxiv or self.url),
            f"{self.key}: a verified DOI, arXiv identifier, or URL is required",
        )
        if self.doi is not None:
            _require(bool(_DOI_RE.fullmatch(self.doi)), f"{self.key}: malformed DOI {self.doi!r}")
        if self.arxiv is not None:
            _require(
                bool(_ARXIV_RE.fullmatch(self.arxiv)),
                f"{self.key}: malformed arXiv identifier {self.arxiv!r}",
            )
        if self.url is not None:
            _require(bool(_URL_RE.fullmatch(self.url)), f"{self.key}: malformed URL {self.url!r}")

        if self.kind == "journal":
            _require(bool(self.venue), f"{self.key}: journal title is required")
            _require(bool(self.volume), f"{self.key}: journal volume is required")
            _require(
                bool(self.pages or self.article_number),
                f"{self.key}: journal pages or article number are required",
            )
            _require(
                bool(self.doi or self.url),
                f"{self.key}: journal reference needs a DOI or URL",
            )
        elif self.kind == "conference":
            _require(bool(self.venue), f"{self.key}: conference title is required")
            _require(
                bool(self.pages or self.article_number),
                f"{self.key}: conference pages or article number are required",
            )
        elif self.kind == "preprint":
            _require(bool(self.arxiv), f"{self.key}: preprint needs an arXiv identifier")
            _require(bool(self.url), f"{self.key}: preprint needs an arXiv URL")
        elif self.kind == "book":
            _require(bool(self.publisher), f"{self.key}: book publisher is required")
        elif self.kind == "software":
            _require(bool(self.url), f"{self.key}: software reference needs a URL")

    def ieee_body(self) -> str:
        """Return the IEEE entry without the ``[n]`` list number."""

        authors = _join_authors(self.authors)
        if self.kind == "journal":
            return self._journal_body(authors)
        if self.kind == "conference":
            return self._conference_body(authors)
        if self.kind == "preprint":
            return self._preprint_body(authors)
        if self.kind == "book":
            return self._book_body(authors)
        return self._software_body(authors)

    def _journal_body(self, authors: str) -> str:
        assert self.venue is not None and self.volume is not None
        body = f'{authors}, "{self.title}," {self.venue}, vol. {self.volume}'
        if self.issue:
            body += f", no. {self.issue}"
        if self.pages:
            body += f", {_page_label(self.pages)}"
        elif self.article_number:
            body += f", Art. no. {self.article_number}"
        body += f", {self.year}"
        return _finish_identifier(body, self)

    def _conference_body(self, authors: str) -> str:
        assert self.venue is not None
        body = f'{authors}, "{self.title}," in {self.venue}'
        if self.volume:
            body += f", vol. {self.volume}"
        body += f", {self.year}"
        if self.pages:
            body += f", {_page_label(self.pages)}"
        elif self.article_number:
            body += f", Art. no. {self.article_number}"
        return _finish_identifier(body, self)

    def _preprint_body(self, authors: str) -> str:
        assert self.arxiv is not None and self.url is not None
        body = f'{authors}, "{self.title}," arXiv:{self.arxiv}, {self.year}.'
        return f"{body} [Online]. Available: {self.url}."

    def _book_body(self, authors: str) -> str:
        assert self.publisher is not None
        publication = (
            f"{self.address}: {self.publisher}, {self.year}"
            if self.address
            else f"{self.publisher}, {self.year}"
        )
        body = f"{authors}, {self.title}. {publication}"
        if self.doi:
            return f"{body}, doi: {self.doi}."
        if self.url:
            return f"{body}. [Online]. Available: {self.url}."
        return f"{body}."

    def _software_body(self, authors: str) -> str:
        assert self.url is not None
        return f'{authors}, "{self.title}," {self.year}. [Online]. Available: {self.url}.'


def _join_authors(authors: tuple[str, ...]) -> str:
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]} and {authors[1]}"
    return ", ".join(authors[:-1]) + f", and {authors[-1]}"


def _page_label(pages: str) -> str:
    return f"pp. {pages}" if "–" in pages or "-" in pages else f"p. {pages}"


def _finish_identifier(body: str, reference: Reference) -> str:
    if reference.doi:
        return f"{body}, doi: {reference.doi}."
    if reference.arxiv:
        body = f"{body}, arXiv:{reference.arxiv}."
        if reference.url:
            body += f" [Online]. Available: {reference.url}."
        return body
    assert reference.url is not None
    return f"{body}. [Online]. Available: {reference.url}."


CORE_REFERENCES: tuple[Reference, ...] = (
    Reference(
        key="mehdizadeh2021",
        kind="journal",
        authors=(
            "S. Mehdizadeh",
            "H. Nabavi",
            "A. Sabo",
            "T. Arora",
            "A. Iaboni",
            "B. Taati",
        ),
        title=(
            "Concurrent validity of human pose tracking in video for measuring gait "
            "parameters in older adults: a preliminary analysis with multiple trackers, "
            "viewing angles, and walking directions"
        ),
        venue="Journal of NeuroEngineering and Rehabilitation",
        volume="18",
        issue="1",
        article_number="139",
        year=2021,
        doi="10.1186/s12984-021-00933-0",
    ),
    Reference(
        key="mehdizadeh2022",
        kind="journal",
        authors=(
            "S. Mehdizadeh",
            "H. Nabavi",
            "A. Sabo",
            "T. Arora",
            "A. Iaboni",
            "B. Taati",
        ),
        title=(
            "The Toronto Older Adults Gait Archive: video and 3D inertial motion capture "
            "data of older adults' walking"
        ),
        venue="Scientific Data",
        volume="9",
        issue="1",
        article_number="398",
        year=2022,
        doi="10.1038/s41597-022-01495-z",
    ),
    Reference(
        key="ng2020",
        kind="journal",
        authors=(
            "K.-D. Ng",
            "S. Mehdizadeh",
            "A. Iaboni",
            "A. Mansfield",
            "A. J. Flint",
            "B. Taati",
        ),
        title=(
            "Measuring gait variables using computer vision to assess mobility and fall "
            "risk in older adults with dementia"
        ),
        venue="IEEE Journal of Translational Engineering in Health and Medicine",
        volume="8",
        article_number="2100609",
        year=2020,
        doi="10.1109/JTEHM.2020.2998326",
    ),
    Reference(
        key="cao2021",
        kind="journal",
        authors=("Z. Cao", "G. Hidalgo", "T. Simon", "S.-E. Wei", "Y. Sheikh"),
        title="OpenPose: realtime multi-person 2D pose estimation using part affinity fields",
        venue="IEEE Transactions on Pattern Analysis and Machine Intelligence",
        volume="43",
        issue="1",
        pages="172–186",
        year=2021,
        doi="10.1109/TPAMI.2019.2929257",
    ),
    Reference(
        key="iskakov2019",
        kind="conference",
        authors=("K. Iskakov", "E. Burkov", "V. Lempitsky", "Y. Malkov"),
        title="Learnable triangulation of human pose",
        venue="Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)",
        pages="7717–7726",
        year=2019,
        doi="10.1109/ICCV.2019.00781",
    ),
    Reference(
        key="regev2026",
        kind="preprint",
        authors=("D. Regev", "E. B. Bamani"),
        title=(
            "Confidence filtering in video-based gait assessment: measurement error "
            "versus selection shift"
        ),
        year=2026,
        arxiv="2610.39704",
        url="https://arxiv.org/abs/2610.39704",
    ),
    Reference(
        key="donahue2026",
        kind="journal",
        authors=(
            "S. Donahue",
            "I. Djuraskovic",
            "K. Shah",
            "F. Sinz",
            "R. Chafetz",
            "R. J. Cotton",
        ),
        title=(
            "EMBC Special Issue: Calibrated uncertainty for trustworthy clinical gait "
            "analysis using probabilistic multiview markerless motion capture"
        ),
        venue="IEEE Transactions on Biomedical Engineering",
        volume="73",
        issue="8",
        pages="2889–2898",
        year=2026,
        doi="10.1109/TBME.2026.3691128",
    ),
    Reference(
        key="cotton2025",
        kind="conference",
        authors=("R. J. Cotton", "F. H. Sinz"),
        title=(
            "Biomechanical reconstruction with confidence intervals from multiview "
            "markerless motion capture"
        ),
        venue="Proc. Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)",
        pages="1–7",
        year=2025,
        doi="10.1109/EMBC58623.2025.11253412",
    ),
    Reference(
        key="pace2026",
        kind="preprint",
        authors=(
            "C. D. Pace",
            "A. M. De Nunzio",
            "C. De Stefano",
            "F. Fontanella",
            "M. Molinara",
        ),
        title=(
            "Uncertainty-aware mapping from 3D keypoints to anatomical landmarks for "
            "markerless biomechanics"
        ),
        year=2026,
        arxiv="2603.26844",
        url="https://arxiv.org/abs/2603.26844",
    ),
    Reference(
        key="li2027",
        kind="journal",
        authors=("Z. Li", "Z. Li", "J. Gao", "Y. Gao"),
        title=(
            "Boundary-aware uncertainty-calibrated markerless multiview lower-limb "
            "pose-to-quality modeling for sports technique assessment"
        ),
        venue="Image and Vision Computing",
        volume="178",
        article_number="106324",
        year=2027,
        doi="10.1016/j.imavis.2026.106324",
    ),
    Reference(
        key="geifman2019",
        kind="conference",
        authors=("Y. Geifman", "R. El-Yaniv"),
        title="SelectiveNet: a deep neural network with an integrated reject option",
        venue="Proc. 36th Int. Conf. Mach. Learn. (ICML)",
        volume="97",
        pages="2151–2159",
        year=2019,
        url="https://proceedings.mlr.press/v97/geifman19a.html",
    ),
    Reference(
        key="angelopoulos2021",
        kind="preprint",
        authors=("A. N. Angelopoulos", "S. Bates"),
        title=(
            "A gentle introduction to conformal prediction and distribution-free "
            "uncertainty quantification"
        ),
        year=2021,
        arxiv="2107.07511",
        url="https://arxiv.org/abs/2107.07511",
    ),
)

ADDITIONAL_REFERENCES: tuple[Reference, ...] = (
    Reference(
        key="zafra2025",
        kind="journal",
        authors=(
            "J. Zafra-Palma",
            "N. Marín-Jiménez",
            "J. Castro-Piñero",
            "M. Cuenca-García",
            "R. Muñoz-Salinas",
            "M. J. Marín-Jiménez",
        ),
        title="Health & Gait: a dataset for gait-based analysis",
        venue="Scientific Data",
        volume="12",
        issue="1",
        article_number="44",
        year=2025,
        doi="10.1038/s41597-024-04327-4",
    ),
    Reference(
        key="fang2023",
        kind="journal",
        authors=(
            "H.-S. Fang",
            "J. Li",
            "H. Tang",
            "C. Xu",
            "H. Zhu",
            "Y. Xiu",
            "Y.-L. Li",
            "C. Lu",
        ),
        title=(
            "AlphaPose: whole-body regional multi-person pose estimation and tracking in real time"
        ),
        venue="IEEE Transactions on Pattern Analysis and Machine Intelligence",
        volume="45",
        issue="6",
        pages="7157–7173",
        year=2023,
        doi="10.1109/TPAMI.2022.3222784",
    ),
    Reference(
        key="stenum2021",
        kind="journal",
        authors=("J. Stenum", "C. Rossi", "R. T. Roemmich"),
        title="Two-dimensional video-based analysis of human gait using pose estimation",
        venue="PLOS Computational Biology",
        volume="17",
        issue="4",
        article_number="e1008935",
        year=2021,
        doi="10.1371/journal.pcbi.1008935",
    ),
    Reference(
        key="wu2019",
        kind="software",
        authors=("Y. Wu", "A. Kirillov", "F. Massa", "W.-Y. Lo", "R. Girshick"),
        title="Detectron2",
        year=2019,
        url="https://github.com/facebookresearch/detectron2",
    ),
    Reference(
        key="geifman2017",
        kind="conference",
        authors=("Y. Geifman", "R. El-Yaniv"),
        title="Selective classification for deep neural networks",
        venue="Adv. Neural Inf. Process. Syst. (NeurIPS)",
        volume="30",
        pages="4878–4887",
        year=2017,
        arxiv="1705.08500",
        url="https://arxiv.org/abs/1705.08500",
    ),
    Reference(
        key="vovk2005",
        kind="book",
        authors=("V. Vovk", "A. Gammerman", "G. Shafer"),
        title="Algorithmic Learning in a Random World",
        publisher="Springer",
        address="New York, NY, USA",
        year=2005,
        doi="10.1007/b106715",
    ),
    Reference(
        key="barber2021",
        kind="journal",
        authors=("R. F. Barber", "E. J. Candès", "A. Ramdas", "R. J. Tibshirani"),
        title="Predictive inference with the jackknife+",
        venue="Annals of Statistics",
        volume="49",
        issue="1",
        pages="486–507",
        year=2021,
        doi="10.1214/20-AOS1965",
    ),
    Reference(
        key="clopper1934",
        kind="journal",
        authors=("C. J. Clopper", "E. S. Pearson"),
        title=("The use of confidence or fiducial limits illustrated in the case of the binomial"),
        venue="Biometrika",
        volume="26",
        issue="4",
        pages="404–413",
        year=1934,
        doi="10.1093/biomet/26.4.404",
    ),
    Reference(
        key="bland1986",
        kind="journal",
        authors=("J. M. Bland", "D. G. Altman"),
        title=(
            "Statistical methods for assessing agreement between two methods of clinical "
            "measurement"
        ),
        venue="The Lancet",
        volume="327",
        issue="8476",
        pages="307–310",
        year=1986,
        doi="10.1016/S0140-6736(86)90837-8",
    ),
    Reference(
        key="collins2015",
        kind="journal",
        authors=(
            "G. S. Collins",
            "J. B. Reitsma",
            "D. G. Altman",
            "K. G. M. Moons",
        ),
        title=(
            "Transparent reporting of a multivariable prediction model for individual "
            "prognosis or diagnosis (TRIPOD): the TRIPOD statement"
        ),
        venue="BMJ",
        volume="350",
        article_number="g7594",
        year=2015,
        doi="10.1136/bmj.g7594",
    ),
    Reference(
        key="steyerberg2014",
        kind="journal",
        authors=("E. W. Steyerberg", "Y. Vergouwe"),
        title=(
            "Towards better clinical prediction models: seven steps for development and "
            "an ABCD for validation"
        ),
        venue="European Heart Journal",
        volume="35",
        issue="29",
        pages="1925–1931",
        year=2014,
        doi="10.1093/eurheartj/ehu207",
    ),
    Reference(
        key="efron1993",
        kind="book",
        authors=("B. Efron", "R. J. Tibshirani"),
        title="An Introduction to the Bootstrap",
        publisher="Chapman & Hall/CRC",
        address="New York, NY, USA",
        year=1993,
        doi="10.1007/978-1-4899-4541-9",
    ),
    Reference(
        key="caruana2004",
        kind="conference",
        authors=(
            "R. Caruana",
            "A. Niculescu-Mizil",
            "G. Crew",
            "A. Ksikes",
        ),
        title="Ensemble selection from libraries of models",
        venue="Proc. 21st Int. Conf. Mach. Learn. (ICML)",
        pages="18",
        year=2004,
        doi="10.1145/1015330.1015432",
    ),
    Reference(
        key="holland1975",
        kind="book",
        authors=("J. H. Holland",),
        title="Adaptation in Natural and Artificial Systems",
        publisher="University of Michigan Press",
        address="Ann Arbor, MI, USA",
        year=1975,
        url="https://openlibrary.org/books/OL5070129M",
    ),
)

FULL_REFERENCES: tuple[Reference, ...] = CORE_REFERENCES + ADDITIONAL_REFERENCES


def format_reference_list(references: tuple[Reference, ...]) -> tuple[str, ...]:
    """Format references as numbered IEEE entries in the given order."""

    return tuple(
        f"[{index}] {reference.ieee_body()}" for index, reference in enumerate(references, start=1)
    )


def deck_reference_list() -> tuple[str, ...]:
    """Return the numbered IEEE core list shown on the deck references slide."""

    return format_reference_list(CORE_REFERENCES)


def full_reference_list() -> tuple[str, ...]:
    """Return the numbered IEEE full list shared by the paper and README."""

    return format_reference_list(FULL_REFERENCES)
