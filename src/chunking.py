"""Découpe les pages nettoyées en passages pour le RAG."""

import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def chunk_page(text: str, max_tokens: int = 800, overlap: int = 100):
    """Produit des passages par lignes entières et leur taille estimée."""
    if not 0 <= overlap < max_tokens:
        raise ValueError("Le chevauchement doit être compris entre 0 et la taille maximale exclue.")

    lines = text.split("\n")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + sum(1 for _ in TOKEN_PATTERN.finditer(line)))

    start = 0
    first_new_line = 0
    while offsets[start] < offsets[-1]:
        remaining = offsets[-1] - offsets[start]
        target = max_tokens
        if remaining > max_tokens:
            # Répartit les lignes pour éviter de laisser un dernier passage très court.
            stride = max_tokens - overlap
            chunk_count = (remaining - overlap + stride - 1) // stride
            target = overlap + (remaining - overlap + chunk_count - 1) // chunk_count

        end = bisect_right(offsets, offsets[start] + target) - 1
        if end <= first_new_line or offsets[end] == offsets[first_new_line]:
            # Inclut la première ligne inédite entière, même si elle dépasse la limite.
            end = bisect_right(offsets, offsets[first_new_line])

        yield "\n".join(lines[start:end]).strip("\n"), offsets[end] - offsets[start]
        if offsets[end] == offsets[-1]:
            break

        first_new_line = end
        if offsets[end + 1] - offsets[end] > max_tokens:
            start = end
        else:
            # Reprend uniquement des lignes qui laissent de la place à du texte inédit.
            overlap_budget = min(overlap, max_tokens - (offsets[end + 1] - offsets[end]))
            start = bisect_left(
                offsets,
                max(offsets[start] + 1, offsets[end] - overlap_budget),
                start + 1,
                end + 1,
            )


def write_chunks(input_path: Path, output_path: Path, max_tokens: int, overlap: int) -> int:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Le fichier de sortie doit différer du fichier d'entrée.")
    if not 0 <= overlap < max_tokens:
        raise ValueError("Le chevauchement doit être compris entre 0 et la taille maximale exclue.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    count = 0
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
                    page = json.loads(line)
                    text = page["text"]
                    reference = f'{page["source"]}:{page["page"]}'
                    if not isinstance(text, str):
                        raise TypeError("Le champ text doit être une chaîne.")
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{input_path}, ligne {line_number} : {error}") from error

                for index, (chunk, estimated_tokens) in enumerate(
                    chunk_page(text, max_tokens, overlap), start=1,
                ):
                    record = {
                        **page,
                        "text": chunk,
                        "chunk_id": f"{reference}:{index}",
                        "estimated_tokens": estimated_tokens,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "pages_clean.jsonl")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "chunks.jsonl")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    try:
        count = write_chunks(args.input, args.output, args.max_tokens, args.overlap)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")

    print(f"{count} passages enregistrés dans {args.output}")


if __name__ == "__main__":
    main()
