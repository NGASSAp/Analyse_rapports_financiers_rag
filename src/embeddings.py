"""Vectorise les passages nettoyés et construit un index FAISS."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import faiss
from model2vec import StaticModel
import numpy as np


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL_NAME = "minishlab/potion-multilingual-128M"


def build_index(input_path: Path, output_path: Path) -> int:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Le fichier de sortie doit différer du fichier d'entrée.")

    records = []
    identifiers = set()
    with input_path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                identifier = record["chunk_id"]
                if not isinstance(identifier, str) or not identifier or identifier in identifiers:
                    raise ValueError("Identifiant de passage vide ou déjà utilisé.")
                if not isinstance(record["text"], str) or not record["text"].strip():
                    raise ValueError("Texte du passage vide ou invalide.")
                if not record["source"] or not isinstance(record["page"], int) or record["page"] < 1:
                    raise ValueError("Référence de page invalide.")
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{input_path}, ligne {line_number} : {error}") from error
            identifiers.add(identifier)
            records.append(record)

    if not records:
        raise ValueError(f"Aucun passage à indexer dans {input_path}.")

    print(f"Chargement du modèle {MODEL_NAME}", flush=True)
    model = StaticModel.from_pretrained(MODEL_NAME)
    vectors = model.encode(
        [record["text"] for record in records], max_length=None,
    )
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if (
        matrix.ndim != 2 or matrix.shape[0] != len(records)
        or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0)
    ):
        raise ValueError("Le modèle a produit des embeddings invalides.")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    # L'archive maintient ensemble l'index et les passages dans l'ordre des vecteurs.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=output_path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        with ZipFile(temporary_path, mode="w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("index.faiss", faiss.serialize_index(index).tobytes())
            archive.writestr(
                "chunks.jsonl",
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            )
            archive.writestr("manifest.json", json.dumps({
                "model": MODEL_NAME,
                "metric": "cosine",
                "dimension": index.d,
                "count": index.ntotal,
            }, indent=2))
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return index.ntotal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "chunks.jsonl")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "faiss_index.zip")
    args = parser.parse_args()
    try:
        count = build_index(args.input, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")
    print(f"{count} vecteurs indexés dans {args.output}")


if __name__ == "__main__":
    main()
