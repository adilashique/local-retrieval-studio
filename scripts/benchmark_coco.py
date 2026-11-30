"""Measure COCO image retrieval and optional document-search contention."""

import argparse
import json
import os
import platform
import tempfile
from itertools import cycle
from pathlib import Path
from time import perf_counter, sleep

from fastapi.testclient import TestClient

from .benchmark_squad import post
from .benchmark_workers import latency


def run(corpus: Path, image_count: int, squad: Path | None) -> dict:
    from app.main import IMAGE_MODEL_VERSION, MODEL_VERSION, app, image_encoder, text_encoder

    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    images = manifest["images"][:image_count]
    if len(images) != image_count:
        raise ValueError(f"Expected {image_count} images, found {len(images)}")
    payloads = [(corpus / "images" / entry["filename"]).read_bytes() for entry in images]
    during = []
    search_queries = []
    image_latencies = []
    ranks = []

    with TestClient(app) as client:
        def search(endpoint: str, query: str) -> tuple[list, float]:
            start = perf_counter()
            result = post(client, endpoint, json={"query": query, "top_k": 5})
            return result["results"], (perf_counter() - start) * 1000

        if squad is not None:
            squad_manifest = json.loads((squad / "manifest.json").read_text(encoding="utf-8"))
            for item in squad_manifest["documents"]:
                filename = item["filename"]
                data = (squad / "documents" / filename).read_bytes()
                result = post(client, "/ingest", files={"upload": (filename, data, "text/plain")})
                if result["status"] != "completed":
                    raise RuntimeError(f"Document ingestion did not complete for {filename}")
            document_queries = [item["query"] for item in squad_manifest["queries"]]
            search("/search", document_queries[0])
            query_cycle = cycle(document_queries)

        image_encoder.encode_image(payloads[0], ".jpg")
        image_encoder.encode_query(images[0]["caption"])
        start = perf_counter()
        pending = {}
        completed = {}
        for entry, data in zip(images, payloads, strict=True):
            job = post(client, "/ingest/jobs", files={
                "upload": (entry["filename"], data, "image/jpeg"),
            })
            pending[job["job_id"]] = entry["image_id"]

        next_poll = next_search = perf_counter()
        while pending:
            now = perf_counter()
            if now - start > 180:
                raise TimeoutError("Image ingestion did not complete in 180 seconds")
            if now >= next_poll:
                for job_id, image_id in list(pending.items()):
                    response = client.get(f"/ingest/jobs/{job_id}")
                    response.raise_for_status()
                    job = response.json()
                    if job["status"] == "failed":
                        raise RuntimeError(f"Image {image_id} failed: {job['error']}")
                    if job["status"] == "completed":
                        completed[image_id] = job["file_id"]
                        del pending[job_id]
                next_poll = perf_counter() + 0.25
            if pending and squad is not None and perf_counter() >= next_search:
                next_search = perf_counter() + 0.2
                query = next(query_cycle)
                search_queries.append(query)
                _, duration = search("/search", query)
                during.append(duration)
            if pending:
                sleep(0.01)
        ingest_seconds = perf_counter() - start

        idle = []
        for query in search_queries:
            _, duration = search("/search", query)
            idle.append(duration)
            sleep(max(0, 0.2 - duration / 1000))

        search("/search/images", images[0]["caption"])
        for entry in images:
            hits, duration = search("/search/images", entry["caption"])
            target = completed[entry["image_id"]]
            rank = next((index for index, hit in enumerate(hits, 1) if hit["file_id"] == target), None)
            image_latencies.append(duration)
            ranks.append({"image_id": entry["image_id"], "caption_id": entry["caption_id"], "rank": rank})

    report = {
        "dataset": manifest["dataset"],
        "seed": manifest["seed"],
        "image_model": IMAGE_MODEL_VERSION,
        "platform": platform.platform(),
        "workers": int(os.environ.get("INGEST_WORKERS", "1")),
        "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
        "mkl_num_threads": os.getenv("MKL_NUM_THREADS"),
        "images": len(completed),
        "ingest_seconds": ingest_seconds,
        "images_per_second": len(completed) / ingest_seconds,
        "top_1_hits": sum(row["rank"] == 1 for row in ranks),
        "top_5_hits": sum(row["rank"] is not None for row in ranks),
        "image_search_ms": latency(image_latencies),
        "per_caption": ranks,
    }
    if squad is not None:
        if not during:
            raise RuntimeError("No document queries overlapped background image ingestion")
        report["document_search"] = {
            "model": MODEL_VERSION,
            "documents": len(squad_manifest["documents"]),
            "during_image_ingestion": latency(during),
            "idle_matched_queries": latency(idle),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--squad", type=Path, help="Add document searches during the image upload")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.images <= 64:
        parser.error("--images must be between 1 and 64")
    corpus = args.corpus.resolve()
    squad = args.squad.resolve() if args.squad else None
    output = args.output.resolve()
    initial_directory = Path.cwd()
    os.environ["SEARCH_CACHE_CAPACITY"] = "0"
    with tempfile.TemporaryDirectory(prefix="coco-benchmark-") as directory:
        os.chdir(directory)
        try:
            report = run(corpus, args.images, squad)
        finally:
            os.chdir(initial_directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_caption"}, indent=2))


if __name__ == "__main__":
    main()
