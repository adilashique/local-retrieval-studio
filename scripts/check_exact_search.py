"""Cross-check the real retrieval endpoints against NumPy dot products."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from .benchmark_squad import post


def run(squad: Path, coco: Path) -> dict:
    from app.main import (
        IMAGE_MODEL_VERSION, MODEL_VERSION, app, database, image_encoder, text_encoder,
    )

    docs = json.loads((squad / "manifest.json").read_text())
    images = json.loads((coco / "manifest.json").read_text())["images"][:5]
    with TestClient(app) as client:
        for root, directory, items, media in (
            (squad, "documents", docs["documents"][:5], "text/plain"),
            (coco, "images", images, "image/jpeg"),
        ):
            for item in items:
                name = item["filename"]
                post(client, "/ingest", files={"upload": (name, (root / directory / name).read_bytes(), media)})

        checks = {}
        for endpoint, records, encoder, queries in (
            ("/search", database.indexed_passages(MODEL_VERSION), text_encoder,
             [row["query"] for row in docs["queries"][:5]]),
            ("/search/images", database.indexed_images(IMAGE_MODEL_VERSION), image_encoder,
             [row["caption"] for row in images]),
        ):
            vectors = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in records])
            max_error = 0.0
            for query in queries:
                scores = vectors @ encoder.encode_query(query)[0]
                expected = np.argsort(-scores)[:5]
                observed = post(client, endpoint, json={"query": query, "top_k": 5})["results"]

                def identifier(row, passage_key):
                    return row["file_id"], row.get("page_number"), row.get(passage_key)

                if [identifier(row, "passage") for row in observed] != [
                    identifier(records[index], "passage_text") for index in expected
                ]:
                    raise RuntimeError(f"Ranking differs from NumPy for {endpoint}")
                error = np.max(np.abs([row["score"] for row in observed] - scores[expected]))
                max_error = max(max_error, float(error))
            if max_error > 1e-5:
                raise RuntimeError(f"Scores differ from NumPy for {endpoint}: {max_error}")
            checks[endpoint] = {
                "vectors": len(records), "queries": len(queries), "top_k": 5,
                "ranking_matches": len(queries), "maximum_absolute_score_error": max_error,
            }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("squad", type=Path)
    parser.add_argument("coco", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    squad, coco, output = args.squad.resolve(), args.coco.resolve(), args.output.resolve()
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="exact-retrieval-") as directory:
        os.chdir(directory)
        try:
            report = run(squad, coco)
        finally:
            os.chdir(cwd)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
