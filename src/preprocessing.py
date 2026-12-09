"""Nettoie les pages extraites des rapports pour le RAG."""

import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
ARTIFACTS = re.compile(
    r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f\u00ad\u200b\u200e\u200f"
    r"\u202a-\u202e\u2060\u2066-\u2069\ufeff\ufffd]"
)
WIDE_SPACES = re.compile(r" {2,}")
BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\t", "  ")
    text = ARTIFACTS.sub("", text)
    lines = []
    for line in text.splitlines():
        # Deux espaces gardent une séparation visible entre les colonnes.
        line = "".join(" " if char.isspace() else char for char in line)
        lines.append(WIDE_SPACES.sub("  ", line.rstrip()))

    return BLANK_LINES.sub("\n\n", "\n".join(lines)).strip("\n")


def preprocess_pages(input_path: Path, output_path: Path) -> tuple[int, int]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Le fichier de sortie doit différer du fichier d'entrée.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    kept = skipped = 0

    try:
        with input_path.open(encoding="utf-8-sig") as source, NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=output_path.parent, delete=False,
        ) as output:
            temporary_path = Path(output.name)
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{input_path}, ligne {line_number} : {error.msg}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"{input_path}, ligne {line_number} : objet JSON attendu.")

                text = record.get("text")
                cleaned = clean_text(text) if isinstance(text, str) else ""
                if not any(char.isalnum() for char in cleaned):
                    skipped += 1
                    continue

                record["text"] = cleaned
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return kept, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "pages.jsonl")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "pages_clean.jsonl")
    args = parser.parse_args()

    try:
        kept, skipped = preprocess_pages(args.input, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")

    print(f"{kept} pages conservées, {skipped} pages inutilisables écartées. Sortie : {args.output}")


if __name__ == "__main__":
    main()
