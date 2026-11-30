"""Measure library scaling, query caching, and duplicate reuse."""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep
from unittest.mock import patch

from fastapi.testclient import TestClient

from .benchmark_squad import post
from .benchmark_workers import latency


def trial(squad: Path, coco: Path, size: int) -> dict:
    from app.main import app, database, image_encoder, text_encoder
    from app.images import IMAGE_MODEL_VERSION
    from app.search import MODEL_VERSION

    document_manifest = json.loads((squad / "manifest.json").read_text(encoding="utf-8"))
    image_manifest = json.loads((coco / "manifest.json").read_text(encoding="utf-8"))
    document_count = size * 2 // 5
    image_count = size - document_count
    documents = document_manifest["documents"][:document_count]
    images = image_manifest["images"][:image_count]
    if len(documents) != document_count or len(images) != image_count:
        raise ValueError(f"Need {document_count} documents and {image_count} images")

    def document_upload(item: dict) -> tuple:
        name = item["filename"]
        words = (squad / "documents" / name).read_text(encoding="utf-8").split()
        return name, " ".join(words[:750]).encode(), "text/plain"

    def image_upload(item: dict) -> tuple:
        name = item["filename"]
        return name, (coco / "images" / name).read_bytes(), "image/jpeg"

    def uploads():
        # Interleave two documents and three images throughout the ingestion run.
        for offset in range(0, size, 5):
            yield from map(document_upload, documents[offset * 2 // 5:offset * 2 // 5 + 2])
            yield from map(image_upload, images[offset * 3 // 5:offset * 3 // 5 + 3])

    text_encoder.encode_documents(["Document warm-up."])
    text_encoder.encode_query("Query warm-up.")
    image_encoder.encode_image(image_upload(images[0])[1], ".jpg")
    image_encoder.encode_query("Query warm-up.")
    counts = {"text_passages_encoded": 0, "images_encoded": 0}
    count_lock = Lock()
    encode_documents = text_encoder.encode_documents
    encode_image = image_encoder.encode_image

    def counted_documents(texts):
        result = encode_documents(texts)
        with count_lock:
            counts["text_passages_encoded"] += len(texts)
        return result

    def counted_image(data, suffix):
        result = encode_image(data, suffix)
        with count_lock:
            counts["images_encoded"] += 1
        return result

    with (
        TestClient(app) as client,
        patch.object(text_encoder, "encode_documents", counted_documents),
        patch.object(image_encoder, "encode_image", counted_image),
    ):
        def submit(upload: tuple) -> int:
            return post(client, "/ingest/jobs", files={"upload": upload})["job_id"]

        pending = set()
        submitted = []
        start = perf_counter()
        for upload in uploads():
            while len(pending) >= 64:
                wait_for_jobs(client, pending)
            if perf_counter() - start > 1200:
                raise TimeoutError("Library ingestion exceeded 20 minutes")
            job = submit(upload)
            submitted.append(job)
            pending.add(job)
            if len(submitted) % 100 == 0:
                print(f"{size} files: queued {len(submitted)}", file=sys.stderr, flush=True)
        while pending:
            if perf_counter() - start > 1200:
                raise TimeoutError("Library ingestion exceeded 20 minutes")
            wait_for_jobs(client, pending)
        elapsed = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if len(set(submitted)) != size or len(database.list_files()) != size:
            raise RuntimeError("Corpus did not produce the expected number of unique files")

        def search_timings(endpoint: str, queries: list[str]) -> dict:
            def search(query: str) -> tuple[list, float]:
                start = perf_counter()
                result = post(client, endpoint, json={"query": query, "top_k": 5})
                return result["results"], (perf_counter() - start) * 1000

            _, first_query_ms = search("Cold index probe.")
            cold = [search(query) for query in queries]
            warm = [search(query) for query in queries]
            if not all(a and a == b for (a, _), (b, _) in zip(cold, warm, strict=True)):
                raise RuntimeError("Warm searches differed from the initial search results")
            return {
                "first_query_with_index_build_ms": first_query_ms,
                "cache_cold": latency([time for _, time in cold]),
                "cache_warm": latency([time for _, time in warm]),
            }

        document_timings = search_timings("/search", list(dict.fromkeys(
            query["query"] for query in document_manifest["queries"][:20]
        )))
        image_timings = search_timings("/search/images", list(dict.fromkeys(
            item["caption"] for item in image_manifest["images"][:20]
        )))

        initial_counts = counts.copy()
        duplicate_start = perf_counter()
        reimported = [submit(upload) for upload in uploads()]
        duplicate_seconds = perf_counter() - duplicate_start
        reused = {key: counts[key] - initial_counts[key] for key in counts}
        if reimported != submitted or any(reused.values()):
            raise RuntimeError("Duplicate uploads did not reuse the existing completed jobs")
        stored_passages = len(database.indexed_passages(MODEL_VERSION))
        stored_images = len(database.indexed_images(IMAGE_MODEL_VERSION))
        if initial_counts != {"text_passages_encoded": stored_passages, "images_encoded": stored_images}:
            raise RuntimeError("Initial embedding counts do not match stored vectors")

    return {
        "files": size,
        "txt_files": document_count,
        "jpeg_files": image_count,
        "pdf_pages": 0,
        "text_passages": stored_passages,
        "image_vectors": stored_images,
        "sqlite_journal_mode": journal_mode(database),
        "ingestion_seconds": elapsed,
        "files_per_second": size / elapsed,
        "peak_rss_through_ingestion_mib": rss,
        "document_search": document_timings,
        "image_search": image_timings,
        "duplicate_reimport": {
            "seconds": duplicate_seconds,
            "initial_encoding": initial_counts,
            "reimport_encoding": reused,
            "reused_job_ids": len(reimported),
        },
    }


def journal_mode(database) -> str:
    with database.connect() as connection:
        return connection.execute("PRAGMA journal_mode").fetchone()[0]


def wait_for_jobs(client: TestClient, pending: set[int]) -> None:
    for job_id in tuple(pending):
        response = client.get(f"/ingest/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["status"] == "failed":
            raise RuntimeError(f"Ingestion job {job_id} failed: {job['error']}")
        if job["status"] == "completed":
            pending.remove(job_id)
    if pending:
        sleep(0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("squad", type=Path)
    parser.add_argument("coco", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    squad, coco = args.squad.resolve(), args.coco.resolve()
    if args.trial is not None:
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="library-scale-") as directory:
            os.chdir(directory)
            try:
                result = trial(squad, coco, args.trial)
            finally:
                os.chdir(cwd)
        print(json.dumps(result))
        return
    if args.output is None or any(size < 5 or size % 5 for size in args.sizes):
        parser.error("Provide --output and positive corpus sizes divisible by five")

    settings = {
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "INGEST_WORKERS": "2",
        "INGEST_QUEUE_CAPACITY": "64", "EMBED_BATCH_SIZE": "1", "SEARCH_CACHE_CAPACITY": "128",
    }
    report = {
        "platform": platform.platform(),
        "processor": next(
            (line.split(":", 1)[1].strip()
             for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
            platform.machine(),
        ),
        "settings": settings,
        "document_word_limit": 750,
        "squad_seed": json.loads((squad / "manifest.json").read_text())["seed"],
        "coco_seed": json.loads((coco / "manifest.json").read_text())["seed"],
        "trials": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        child = subprocess.run(
            [sys.executable, "-m", "scripts.benchmark_library", str(squad), str(coco),
             "--trial", str(size)],
            env={**os.environ, **settings}, check=True, stdout=subprocess.PIPE, text=True, timeout=1260,
        )
        report["trials"].append(json.loads(child.stdout))
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Finished {size} files", flush=True)


if __name__ == "__main__":
    main()
