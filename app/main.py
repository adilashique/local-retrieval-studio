import logging
import hashlib
import os
import pickle
from contextlib import ExitStack, asynccontextmanager, contextmanager
from io import BytesIO
from itertools import batched
from tempfile import TemporaryFile
from typing import Literal
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .database import Database, FileBusyError
from .images import IMAGE_MODEL_VERSION, IMAGE_SUFFIXES, ImageEncoder, ImageSearch
from .ingestion import IngestionWorkers
from .search import CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_EMBED_BATCH_SIZE, MODEL_NAME, MODEL_VERSION, TextEncoder, TextSearch


database = Database()
database.migrate_equivalent_model(MODEL_NAME, f"{MODEL_NAME}/words-v1-250-40")
text_encoder = TextEncoder(
    batch_size=int(os.getenv("EMBED_BATCH_SIZE", str(DEFAULT_EMBED_BATCH_SIZE)))
)
cache_capacity = int(os.getenv("SEARCH_CACHE_CAPACITY", "128"))
text_search = TextSearch(database, text_encoder, cache_capacity)
image_encoder = ImageEncoder()
image_search = ImageSearch(database, image_encoder, cache_capacity)
uploads_directory = Path("data/uploads")
uploads_directory.mkdir(parents=True, exist_ok=True)
upload_locks = [Lock() for _ in range(64)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    capacity = int(os.getenv("INGEST_QUEUE_CAPACITY", "64"))
    worker_count = int(os.getenv("INGEST_WORKERS", "1"))
    if capacity < 1 or worker_count < 1:
        raise ValueError("INGEST_QUEUE_CAPACITY and INGEST_WORKERS must be positive")
    workers = IngestionWorkers(
        database, (MODEL_VERSION, IMAGE_MODEL_VERSION), index_upload, worker_count
    )
    workers.start()
    app.state.ingestion_workers = workers
    app.state.ingestion_capacity = capacity
    try:
        yield
    finally:
        workers.stop()


app = FastAPI(title="Local Retrieval System", lifespan=lifespan)
web_directory = Path(__file__).resolve().parent / "web"
app.mount("/assets", StaticFiles(directory=web_directory), name="assets")


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    return FileResponse(web_directory / "index.html", media_type="text/html")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = Field(default=None, max_length=80)


class DocumentSearchRequest(SearchRequest):
    file_type: Literal["pdf", "text"] | None = None


class CategoryRequest(BaseModel):
    category: str = Field(min_length=1, max_length=80)


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/files")
def files() -> list[dict]:
    return database.list_files()


@app.get("/files/{file_id}/passages")
def passages(file_id: int) -> list[dict]:
    if not any(item["id"] == file_id for item in database.list_files()):
        raise HTTPException(status_code=404, detail="File not found")
    return database.list_passages(file_id)


@app.get("/files/{file_id}/content")
def source_file(file_id: int) -> FileResponse:
    record = database.get_file(file_id)
    if record is None or record["status"] != "completed":
        raise HTTPException(status_code=404, detail="Source file not found")
    path = Path(record["path"]).resolve()
    media_types = {
        ".pdf": "application/pdf", ".txt": "text/plain",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    }
    media_type = media_types.get(path.suffix.lower())
    if not media_type or path.parent != uploads_directory.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Source file not found")
    return FileResponse(path, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})


def read_upload(upload: UploadFile) -> tuple[bytes, str, str]:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in {".pdf", ".txt"} and suffix not in IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Supported files are PDF, TXT, JPEG, and PNG",
        )

    data = upload.file.read()
    if suffix == ".jpeg":
        suffix = ".jpg"
    return data, suffix, file_hash(data)


@app.post("/ingest")
def ingest(upload: UploadFile = File(...)) -> dict:
    data, suffix, digest = read_upload(upload)
    try:
        return index_upload(data, suffix, digest)
    except Exception as error:
        raise HTTPException(status_code=500, detail="File ingestion failed") from error


@app.post("/ingest/jobs", status_code=202)
def submit_job(request: Request, upload: UploadFile = File(...)) -> dict:
    data, suffix, digest = read_upload(upload)
    model = model_for(suffix)
    job_id = database.enqueue(digest, suffix, model, data, request.app.state.ingestion_capacity)
    if job_id is None:
        raise HTTPException(status_code=429, detail="Ingestion queue is full", headers={"Retry-After": "1"})
    request.app.state.ingestion_workers.wake()
    return {"job_id": job_id}


@app.get("/ingest/jobs/{job_id}")
def job_status(job_id: int) -> dict:
    job = database.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return job


def model_for(suffix: str) -> str:
    return IMAGE_MODEL_VERSION if suffix in IMAGE_SUFFIXES else MODEL_VERSION


def file_type_for(suffix: str) -> str:
    if suffix in IMAGE_SUFFIXES:
        return "image"
    return "pdf" if suffix == ".pdf" else "text"


def lock_index(digest: str) -> int:
    return int(digest[:2], 16) % len(upload_locks)


def invalidate_file_type(file_type: str) -> None:
    (image_search if file_type == "image" else text_search).invalidate()


def encode_passages(chunks, start: int = 0) -> list[tuple[int | None, str, int, bytes]]:
    if not chunks:
        return []
    vectors = text_encoder.encode_documents([text for _, text in chunks])
    return [
        (page, text, index, vector.astype(np.float32, copy=False).tobytes())
        for index, ((page, text), vector) in enumerate(zip(chunks, vectors, strict=True), start)
    ]


@contextmanager
def prepare_embeddings(data: bytes, suffix: str):
    if suffix in IMAGE_SUFFIXES:
        yield (), image_encoder.encode_image(data, suffix).tobytes(), 0
        return
    if suffix == ".txt":
        rows = encode_passages([(None, chunk) for chunk in chunk_text(data.decode("utf-8"))])
        yield rows, None, len(rows)
        return

    # Stage each bounded batch before opening the SQLite write transaction.
    pages = PdfReader(BytesIO(data)).pages
    passages = (
        (number, chunk)
        for number, page in enumerate(pages, start=1)
        for chunk in chunk_text(page.extract_text() or "")
    )
    count = 0
    with TemporaryFile() as staged:
        for batch in batched(passages, getattr(text_encoder, "batch_size", DEFAULT_EMBED_BATCH_SIZE)):
            for row in encode_passages(batch, count):
                pickle.dump(row, staged)
                count += 1
        staged.seek(0)
        yield (pickle.load(staged) for _ in range(count)), None, count


def index_upload(data: bytes, suffix: str, digest: str) -> dict:
    with upload_locks[lock_index(digest)]:
        destination = uploads_directory / f"{digest}{suffix}"
        path = str(destination)
        model = model_for(suffix)
        file_type = file_type_for(suffix)
        if database.is_indexed(path, digest, model):
            file_id = database.file_id_for_path(path)
            if file_id is None:
                raise RuntimeError("Indexed file record disappeared")
            return {
                "file_id": file_id, "sha256": digest,
                "passage_count": database.passage_count(file_id), "status": "already_indexed",
            }
        file_id, _ = database.add_file(path, digest, file_type)
        try:
            with prepare_embeddings(data, suffix) as (passages, image, count):
                destination.write_bytes(data)
                database.publish_file(file_id, passages, model, image)
            invalidate_file_type(file_type)
        except Exception as error:
            database.fail_file(file_id, str(error))
            raise
        return {
            "file_id": file_id, "sha256": digest,
            "passage_count": count, "status": "completed",
        }


def remove_upload(path: Path) -> None:
    if path.resolve().parent == uploads_directory.resolve():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logging.getLogger(__name__).exception("Could not remove %s", path)


def require_file(file_id: int) -> dict:
    record = database.get_file(file_id)
    if record is None:
        raise HTTPException(status_code=404, detail="File not found")
    return record


def locked_file(file_id: int, record: dict) -> dict:
    current = require_file(file_id)
    if current["path"] != record["path"]:
        raise HTTPException(status_code=409, detail="File changed during this operation")
    return current


@app.put("/files/{file_id}")
def replace_file(file_id: int, upload: UploadFile = File(...)) -> dict:
    data, suffix, digest = read_upload(upload)
    record = require_file(file_id)
    destination = uploads_directory / f"{digest}{suffix}"
    model = model_for(suffix)
    file_type = file_type_for(suffix)
    with ExitStack() as locks:
        for index in sorted({lock_index(record["sha256"]), lock_index(digest)}):
            locks.enter_context(upload_locks[index])
        current = locked_file(file_id, record)
        if current["status"] != "completed":
            raise HTTPException(status_code=409, detail="Only completed files can be replaced")
        if current["path"] == str(destination):
            return {"file_id": file_id, "sha256": digest, "status": "already_indexed"}
        if database.file_id_for_path(str(destination)) is not None:
            raise HTTPException(status_code=409, detail="Replacement is already in the library")
        try:
            with prepare_embeddings(data, suffix) as (passages, image, _):
                destination.write_bytes(data)
                try:
                    database.publish_file(
                        file_id, passages, model, image, (str(destination), digest, file_type)
                    )
                except Exception:
                    remove_upload(destination)
                    raise
        except FileBusyError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except (ValueError, OSError, PdfReadError) as error:
            raise HTTPException(status_code=422, detail="Could not read replacement file") from error
        invalidate_file_type(current["file_type"])
        if (current["file_type"] == "image") != (file_type == "image"):
            invalidate_file_type(file_type)
        remove_upload(Path(current["path"]))
        return {"file_id": file_id, "sha256": digest, "status": "completed"}


@app.delete("/files/{file_id}", status_code=204)
def delete_file(file_id: int) -> None:
    record = require_file(file_id)
    with upload_locks[lock_index(record["sha256"])]:
        current = locked_file(file_id, record)
        try:
            database.delete_file(file_id)
        except FileBusyError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        invalidate_file_type(current["file_type"])
        remove_upload(Path(current["path"]))


@app.get("/categories")
def categories() -> list[str]:
    return database.list_categories()


@app.get("/files/{file_id}/category")
def category(file_id: int) -> dict:
    record = require_file(file_id)
    suggestions = {"pdf": "Documents", "text": "Notes", "image": "Photographs"}
    return {
        "suggested": suggestions[record["file_type"]],
        "category": database.category_for(file_id),
    }


@app.put("/files/{file_id}/category")
def edit_category(file_id: int, request: CategoryRequest) -> dict:
    category = request.category.strip()
    if not category:
        raise HTTPException(status_code=422, detail="Category cannot be blank")
    if not database.set_category(file_id, category):
        raise HTTPException(status_code=404, detail="Searchable file not found")
    text_search.invalidate()
    image_search.invalidate()
    return {"category": category}


@app.post("/search")
def search(request: DocumentSearchRequest) -> dict:
    return {
        "query": request.query,
        "model": MODEL_VERSION,
        "results": text_search.search(request.query, request.top_k, request.file_type, request.category),
    }


@app.post("/search/images")
def search_images(request: SearchRequest) -> dict:
    return {
        "query": request.query,
        "model": IMAGE_MODEL_VERSION,
        "results": image_search.search(request.query, request.top_k, category=request.category),
    }
