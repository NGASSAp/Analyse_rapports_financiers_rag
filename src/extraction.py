"""Extrait le contenu des rapports PDF page par page pour le RAG."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _extract_pages(report: Path) -> list[str]:
    with pymupdf.open(report) as document:
        return [page.get_text(sort=True) for page in document]


def extract_reports(input_dir: Path, output_path: Path) -> tuple[int, int]:
    if not input_dir.is_dir():
        raise ValueError(f"Dossier de rapports introuvable : {input_dir}")

    reports = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not reports:
        raise ValueError(f"Aucun rapport PDF dans {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    page_count = 0

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=output_path.parent, delete=False,
        ) as output:
            temporary_path = Path(output.name)
            for report in reports:
                try:
                    pages = _extract_pages(report)
                except Exception as error:
                    raise RuntimeError(f"Extraction impossible pour {report.name} : {error}") from error

                report_page_count = 0
                for page_number, page in enumerate(pages, start=1):
                    content = page.strip()
                    if not content:
                        continue
                    record = {"source": report.name, "page": page_number, "text": content}
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    report_page_count += 1

                if not report_page_count:
                    raise ValueError(f"Aucune page exploitable dans {report.name}")
                page_count += report_page_count

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return len(reports), page_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed" / "pages.jsonl")
    args = parser.parse_args()

    try:
        report_count, page_count = extract_reports(args.input_dir, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")

    print(f"{page_count} pages extraites de {report_count} rapport(s) dans {args.output}")


if __name__ == "__main__":
    main()
