"""Measure the SQuAD retrieval baseline through the FastAPI endpoints."""

import argparse
import json
import math
import os
import platform
import re
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient


def relevant_passage(result: dict, file_id: int, document: str, query: dict) -> bool:
    if result["file_id"] != file_id or not result["passage"]:
        return False
    context_start = document.index(query["reference_passage"])
    passage_pattern = r"\s+".join(re.escape(word) for word in result["passage"].split())
    for match in re.finditer(passage_pattern, document):
        for answer in query["answers"]:
            start = context_start + answer["answer_start"]
            if match.start() <= start and start + len(answer["text"]) <= match.end():
                return True
    return False


def post(client: TestClient, endpoint: str, **kwargs) -> dict:
    response = client.post(endpoint, **kwargs)
    response.raise_for_status()
    return response.json()


def run(corpus: Path) -> dict:
    from app.main import MODEL_VERSION, app, text_encoder

    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    documents = {
        entry["filename"]: (corpus / "documents" / entry["filename"]).read_text(encoding="utf-8")
        for entry in manifest["documents"]
    }
    files = {}
    elapsed = []
    with TestClient(app) as client:
        start = perf_counter()
        text_encoder.encode_documents(["Model warm-up passage."])
        model_warmup = perf_counter() - start
        for filename, document in documents.items():
            start = perf_counter()
            files[filename] = post(
                client, "/ingest", files={"upload": (filename, document.encode(), "text/plain")}
            )
            elapsed.append(perf_counter() - start)
            if files[filename]["status"] != "completed":
                raise RuntimeError(f"Ingestion did not complete for {filename}")
            if len(files) % 10 == 0 or len(files) == len(documents):
                print(f"Ingested {len(files)}/{len(documents)} documents", file=sys.stderr)

        def search(query: dict) -> tuple[list, float]:
            start = perf_counter()
            response = post(client, "/search", json={"query": query["query"], "top_k": 5})
            return response["results"], (perf_counter() - start) * 1000

        _, first_query_ms = search(manifest["queries"][0])
        observations = []
        for query in manifest["queries"]:
            results, milliseconds = search(query)
            filename = query["expected_filename"]
            hit = any(
                relevant_passage(result, files[filename]["file_id"], documents[filename], query)
                for result in results
            )
            observations.append({"id": query["id"], "hit_at_5": hit, "latency_ms": milliseconds})

    timings = sorted(row["latency_ms"] for row in observations)
    total_ingest = sum(elapsed)
    hits = sum(row["hit_at_5"] for row in observations)
    return {
        "dataset": manifest["dataset"],
        "source": manifest["source"],
        "seed": manifest["seed"],
        "model": MODEL_VERSION,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "documents": len(files),
        "passages": sum(file["passage_count"] for file in files.values()),
        "model_warmup_seconds": model_warmup,
        "ingest_seconds": total_ingest,
        "documents_per_second": len(files) / total_ingest,
        "queries": len(observations),
        "hits_at_5": hits,
        "hit_rate_at_5": hits / len(observations),
        "first_query_ms": first_query_ms,
        "median_query_ms": statistics.median(timings),
        "p95_query_ms": timings[math.ceil(0.95 * len(timings)) - 1],
        "per_query": observations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = args.corpus.resolve()
    output = args.output.resolve()
    original_directory = Path.cwd()
    os.environ["SEARCH_CACHE_CAPACITY"] = "0"
    with tempfile.TemporaryDirectory(prefix="squad-baseline-") as work_directory:
        os.chdir(work_directory)
        try:
            results = run(corpus)
        finally:
            os.chdir(original_directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items() if key != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
