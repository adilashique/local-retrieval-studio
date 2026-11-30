"""Kill an ingestion process and verify recovery against the same SQLite library."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient

from .benchmark_squad import post


def verify_in_child(directory: Path, documents: list[Path], phase: str) -> None:
    os.chdir(directory)
    from app.main import MODEL_VERSION, app, chunk_text, database, text_encoder

    with TestClient(app) as client:
        def submit(document: Path) -> int:
            return post(client, "/ingest/jobs", files={
                "upload": (document.name, document.read_bytes(), "text/plain"),
            })["job_id"]

        def status(job_id: int) -> dict:
            response = client.get(f"/ingest/jobs/{job_id}")
            response.raise_for_status()
            job = response.json()
            if job["status"] == "failed":
                raise RuntimeError(f"Job {job_id} failed: {job['error']}")
            return job

        marker = directory / "jobs.json"
        if phase == "interrupt":
            text_encoder.encode_documents(["Model warm-up passage."])
            job_ids = [submit(document) for document in documents]
            deadline = monotonic() + 45
            while monotonic() < deadline:
                jobs = [status(job_id) for job_id in job_ids]
                if any(job["status"] == "running" for job in jobs):
                    temporary = marker.with_suffix(".tmp")
                    temporary.write_text(json.dumps(job_ids), encoding="utf-8")
                    temporary.replace(marker)
                    sleep(60)
                    raise TimeoutError("Parent did not kill ingestion process")
                sleep(0.01)
            raise TimeoutError("No running job was observed")

        job_ids = json.loads(marker.read_text(encoding="utf-8"))
        deadline = monotonic() + 90
        while monotonic() < deadline:
            jobs = [status(job_id) for job_id in job_ids]
            if all(job["status"] == "completed" for job in jobs):
                break
            sleep(0.05)
        else:
            raise TimeoutError("Restarted process did not complete all jobs")

        assert [submit(document) for document in documents] == job_ids
        expected = {
            job["file_id"]: chunk_text(document.read_text(encoding="utf-8"))
            for job, document in zip(jobs, documents, strict=True)
        }
        assert len(expected) == len(documents) == len(database.list_files())
        indexed = database.indexed_passages(MODEL_VERSION)
        assert len(indexed) == sum(map(len, expected.values()))
        for file_id, passages in expected.items():
            assert [row["passage_text"] for row in indexed if row["file_id"] == file_id] == passages
        results = post(client, "/search", json={"query": "history and development"})["results"]
        assert results and all(row["file_id"] in expected for row in results)
        print(json.dumps({
            "recovered_jobs": jobs,
            "unique_files": len(expected),
            "searchable_passages": len(indexed),
            "duplicate_submissions_reused_job_ids": True,
            "search_returned_results": True,
        }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("interrupt", "restart"), help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    corpus = args.corpus.resolve()
    documents = sorted(
        (corpus / "documents").glob("*.txt"),
        key=lambda document: (-document.stat().st_size, document.name),
    )[:2]
    if len(documents) != 2:
        parser.error("The corpus must contain at least two TXT documents")
    if args.phase:
        verify_in_child(args.directory, documents, args.phase)
        return
    if args.output is None:
        parser.error("--output is required")

    with tempfile.TemporaryDirectory(prefix="ingestion-recovery-") as temp:
        directory = Path(temp)
        marker = directory / "jobs.json"
        command = [
            sys.executable, "-m", "scripts.check_ingestion_recovery",
            str(corpus), "--directory", temp, "--phase",
        ]
        environment = {
            **os.environ,
            "INGEST_WORKERS": "1",
            "INGEST_QUEUE_CAPACITY": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        process = subprocess.Popen([*command, "interrupt"], env=environment)
        try:
            deadline = monotonic() + 90
            while not marker.exists():
                if process.poll() is not None or monotonic() >= deadline:
                    raise RuntimeError("Ingestion process never reached a running job")
                sleep(0.01)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
        if process.returncode != -9:
            raise RuntimeError(f"Expected SIGKILL, got process return code {process.returncode}")

        with sqlite3.connect(directory / "data" / "retrieval.db") as connection:
            interrupted = connection.execute(
                "SELECT id, status FROM ingestion_jobs ORDER BY id"
            ).fetchall()
            published_before_restart = connection.execute(
                "SELECT COUNT(*) FROM passages JOIN files ON passages.file_id = files.id "
                "JOIN ingestion_jobs ON ingestion_jobs.sha256 = files.sha256 "
                "WHERE ingestion_jobs.status IN ('running', 'queued')"
            ).fetchone()[0]
        assert any(status == "running" for _, status in interrupted)
        assert published_before_restart == 0
        resumed = subprocess.run(
            [*command, "restart"], env=environment, check=True, text=True,
            stdout=subprocess.PIPE, timeout=120,
        )
        report = {
            "signal": "SIGKILL",
            "documents": [document.name for document in documents],
            "jobs_after_kill": [{"id": job_id, "status": status} for job_id, status in interrupted],
            "unfinished_job_passages_after_kill": published_before_restart,
            **json.loads(resumed.stdout),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
