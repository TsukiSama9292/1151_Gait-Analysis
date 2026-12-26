"""產生影片修復研究的中文論文（DOCX 與 PDF，最多五頁）。

公開的稿件沒有姓名。要繳交時，用 ``--authors`` 指定放在版控以外的文字檔，每行一列。

Usage:
    uv run gait research-paper --out results/paper/影片修復與步頻量測.docx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    libreoffice_version,
    new_run_manifest,
    sha256_file,
)
from gait_analysis.research_figures import FIGURES_MANIFEST
from gait_analysis.research_paper import build_research_paper

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AUTHORS = ("〔作者姓名〕", "〔課程名稱〕　〔指導老師〕")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = REPO_ROOT / "docs" / "research-paper"
    parser.add_argument("--manuscript", type=Path, default=source / "paper.md")
    parser.add_argument("--references", type=Path, default=source / "references.json")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--figures", type=Path, default=REPO_ROOT / "results" / "figures")
    parser.add_argument("--authors", type=Path, default=None, help="作者列的文字檔，不要提交")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    authors = DEFAULT_AUTHORS
    if args.authors is not None:
        lines = args.authors.read_text(encoding="utf-8").splitlines()
        authors = tuple(line.strip() for line in lines if line.strip())
    manifest_path = args.out.with_suffix(".manifest.json")
    outputs = (args.out, args.out.with_suffix(".pdf"), manifest_path)
    try:
        _require_current_figures(args.figures, args.results)
        paper = build_research_paper(
            args.manuscript,
            args.references,
            args.results,
            args.figures,
            args.out,
            authors=authors,
        )
        manifest = new_run_manifest(
            config={
                "named_authors": args.authors is not None,
                "pdf_renderer_version": libreoffice_version(),
            },
            input_paths=[*paper.input_paths, args.figures / FIGURES_MANIFEST],
            seed=0,
            repo_root=args.repo_root,
            ignore_paths=list(outputs),
            notes={"stage": "research_paper", "pages": paper.page_count, "numbers": paper.numbers},
        )
        for path in (paper.docx_path, paper.pdf_path):
            manifest.record_output(path, display_path=display_path(path, args.repo_root))
        manifest.mark_finished()
        manifest.write(manifest_path)
    except (StageError, OSError) as exc:
        # 不留下舊的或沒有執行清單的成品。
        for path in outputs:
            path.unlink(missing_ok=True)
        parser.error(str(exc))
    print(json.dumps({"pages": paper.page_count, "pdf": str(paper.pdf_path)}, ensure_ascii=False))
    return 0


def _require_current_figures(figures_dir: Path, results_dir: Path) -> None:
    """圖必須由目前的結果檔畫出，畫完也沒有改過；否則舊圖會配上新的數字。"""

    path = figures_dir / FIGURES_MANIFEST
    if not path.is_file():
        raise StageError("paper", f"沒有圖的執行清單 {path.name}，先執行 research-figures")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for records, folder in ((manifest["inputs"], results_dir), (manifest["outputs"], figures_dir)):
        for record in records:
            own = folder / Path(record["path"]).name
            if own.is_file() and sha256_file(own) != record["sha256"]:
                raise StageError("paper", f"{own.name} 和畫圖時不同，先重新執行 research-figures")


if __name__ == "__main__":
    sys.exit(main())
