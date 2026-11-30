"""Compare background ingestion configurations in fresh processes on Linux."""

import argparse
import itertools
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter, sleep

from fastapi.testclient import TestClient

from .benchmark_squad import post, relevant_passage


def latency(samples: list[float]) -> dict:
    ordered = sorted(samples)
    if not ordered:
        return {"samples": 0, "median_ms": None, "p95_ms": None}
    return {
        "samples": len(samples),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def trial(corpus: Path) -> dict:
    from app.main import MODEL_VERSION, app, text_encoder

    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    documents = {
        item["filename"]: (corpus / "documents" / item["filename"]).read_bytes()
        for item in manifest["documents"]
    }
    queries = manifest["queries"]
    file_ids = {}
    loaded_latencies = []
    loaded_empty = 0
    workers = int(os.environ["INGEST_WORKERS"])

    with TestClient(app) as client:
        text_encoder.encode_documents(["Model warm-up passage."])

        def search(query: dict) -> tuple[list, float]:
            start = perf_counter()
            response = post(client, "/search", json={"query": query["query"], "top_k": 5})
            return response["results"], (perf_counter() - start) * 1000

        start = perf_counter()
        pending = {}
        for filename, document in documents.items():
            job = post(
                client, "/ingest/jobs", files={"upload": (filename, document, "text/plain")}
            )
            pending[job["job_id"]] = filename

        next_poll = perf_counter()
        next_query = next_poll
        workload = itertools.cycle(queries)
        while pending:
            now = perf_counter()
            if now - start >= 600:
                raise TimeoutError(f"{len(pending)} ingestion jobs still pending")
            if now >= next_poll:
                for job_id, filename in list(pending.items()):
                    response = client.get(f"/ingest/jobs/{job_id}")
                    response.raise_for_status()
                    job = response.json()
                    if job["status"] == "failed":
                        raise RuntimeError(f"Ingestion failed for {filename}: {job['error']}")
                    if job["status"] == "completed":
                        file_ids[filename] = job["file_id"]
                        del pending[job_id]
                        if len(file_ids) % 10 == 0:
                            print(
                                f"{workers} worker(s), batch {text_encoder.batch_size}: "
                                f"{len(file_ids)}/{len(documents)} complete",
                                file=sys.stderr,
                                flush=True,
                            )
                next_poll = perf_counter() + 1
            if not pending:
                break
            if file_ids and perf_counter() >= next_query:
                next_query = perf_counter() + 0.2
                results, duration = search(next(workload))
                loaded_latencies.append(duration)
                loaded_empty += not results
            sleep(0.01)
        ingest_seconds = perf_counter() - start
        peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

        search(queries[0])
        idle_latencies = []
        hits = 0
        for cycle in range(5):
            for query in queries:
                results, duration = search(query)
                idle_latencies.append(duration)
                if cycle == 0:
                    filename = query["expected_filename"]
                    document = documents[filename].decode("utf-8")
                    hits += any(
                        relevant_passage(result, file_ids[filename], document, query)
                        for result in results
                    )

    return {
        "workers": workers,
        "embedding_batch_size": text_encoder.batch_size,
        "model": MODEL_VERSION,
        "documents_completed": len(file_ids),
        "ingest_seconds": ingest_seconds,
        "documents_per_second": len(file_ids) / ingest_seconds,
        "peak_rss_through_ingestion_mib": peak_rss_mib,
        "search_during_ingestion": latency(loaded_latencies),
        "empty_searches_during_ingestion": loaded_empty,
        "search_after_ingestion": latency(idle_latencies),
        "hits_at_5_after_ingestion": hits,
        "quality_queries": len(queries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--worker-trial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    corpus = args.corpus.resolve()
    if args.worker_trial:
        with tempfile.TemporaryDirectory(prefix="squad-workers-") as directory:
            initial_directory = Path.cwd()
            os.chdir(directory)
            try:
                result = trial(corpus)
            finally:
                os.chdir(initial_directory)
        print(json.dumps(result))
        return
    if args.output is None:
        parser.error("--output is required")
    if any(count < 1 for count in args.workers):
        parser.error("--workers requires positive counts")
    if any(size < 1 for size in args.batch_sizes):
        parser.error("--batch-sizes requires positive sizes")

    settings = {
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "INGEST_QUEUE_CAPACITY": "64", "SEARCH_CACHE_CAPACITY": "0",
    }
    report = {"platform": platform.platform(), "settings": settings, "trials": []}
    for workers, batch_size in itertools.product(args.workers, args.batch_sizes):
        process = subprocess.run(
            [sys.executable, "-m", "scripts.benchmark_workers", str(corpus), "--worker-trial"],
            env={
                **os.environ,
                **settings,
                "INGEST_WORKERS": str(workers),
                "EMBED_BATCH_SIZE": str(batch_size),
            },
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            timeout=660,
        )
        report["trials"].append(json.loads(process.stdout))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
