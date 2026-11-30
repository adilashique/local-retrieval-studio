"""Export a deterministic document retrieval fixture from SQuAD 1.1."""

import argparse
import json
import random
from pathlib import Path


def prepare(source: Path, output: Path, document_count: int, query_count: int, seed: int) -> None:
    dataset = json.loads(source.read_text(encoding="utf-8"))
    if dataset.get("version") != "1.1":
        raise ValueError("Expected a SQuAD 1.1 JSON file")

    articles = {article["title"]: article for article in dataset["data"]}
    if not 0 < query_count <= document_count <= len(articles):
        raise ValueError(
            f"Expected 1 <= queries <= documents <= {len(articles)} available articles"
        )

    rng = random.Random(seed)
    titles = rng.sample(sorted(articles), document_count)
    output.mkdir(parents=True, exist_ok=False)
    documents_dir = output / "documents"
    documents_dir.mkdir()
    documents = []
    queries = []
    for index, title in enumerate(titles, start=1):
        paragraphs = articles[title]["paragraphs"]
        filename = f"article-{index:03d}.txt"
        (documents_dir / filename).write_text(
            "\n\n".join(paragraph["context"] for paragraph in paragraphs) + "\n",
            encoding="utf-8",
        )
        documents.append({"filename": filename, "title": title})
        if index <= query_count:
            candidates = [
                (paragraph["context"], qa)
                for paragraph in paragraphs
                for qa in paragraph["qas"]
                if qa["answers"]
            ]
            context, qa = rng.choice(candidates)
            queries.append(
                {
                    "id": qa["id"],
                    "query": qa["question"],
                    "expected_filename": filename,
                    "reference_passage": context,
                    "answers": qa["answers"],
                }
            )

    manifest = {
        "dataset": "SQuAD 1.1",
        "source": source.name,
        "seed": seed,
        "documents": documents,
        "queries": queries,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official SQuAD 1.1 JSON file")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--documents", type=int, default=50)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--seed", type=int, default=532)
    args = parser.parse_args()
    try:
        prepare(args.source, args.output, args.documents, args.queries, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
