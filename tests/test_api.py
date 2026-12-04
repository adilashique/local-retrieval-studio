from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.database import Database
from app.main import MODEL_VERSION, app, file_hash, image_search, text_search


client = TestClient(app)


class FakeEncoder:
    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [[1.0, 0.0] if "cats" in text.lower() else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )

    def encode_query(self, query: str) -> np.ndarray:
        return np.asarray(
            [[1.0, 0.0] if "cats" in query.lower() else [0.0, 1.0]],
            dtype=np.float32,
        )


def use_test_services(monkeypatch, database: Database) -> FakeEncoder:
    encoder = FakeEncoder()
    monkeypatch.setattr("app.main.database", database)
    monkeypatch.setattr("app.main.text_encoder", encoder)
    monkeypatch.setattr(text_search, "database", database)
    monkeypatch.setattr(text_search, "encoder", encoder)
    text_search.invalidate()
    return encoder


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_text_ingestion(tmp_path: Path, monkeypatch) -> None:
    test_database = Database(str(tmp_path / "test.db"))
    use_test_services(monkeypatch, test_database)

    response = client.post(
        "/ingest",
        files={"upload": ("example.txt", b"hello world " * 20, "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["passage_count"] >= 1


def test_semantic_search_and_duplicate_reuse(tmp_path: Path, monkeypatch) -> None:
    test_database = Database(str(tmp_path / "test.db"))
    encoder = use_test_services(monkeypatch, test_database)

    cat_file = ("cats.txt", b"Cats purr and like warm places.", "text/plain")
    other_file = ("ocean.txt", b"The ocean has waves and salt water.", "text/plain")
    first_ingestion = client.post("/ingest", files={"upload": cat_file})
    client.post("/ingest", files={"upload": other_file})
    duplicate_ingestion = client.post("/ingest", files={"upload": cat_file})

    assert first_ingestion.status_code == 200
    assert duplicate_ingestion.json()["status"] == "already_indexed"

    response = client.post(
        "/search",
        json={"query": "Tell me about cats", "top_k": 5},
    )

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["passage"] == "Cats purr and like warm places."
    assert result["score"] == 1.0
    assert encoder is text_search.encoder


def test_background_ingestion_recovers_and_deduplicates(tmp_path: Path, monkeypatch) -> None:
    database = Database(str(tmp_path / "test.db"))
    use_test_services(monkeypatch, database)
    monkeypatch.setattr("app.main.uploads_directory", tmp_path)
    monkeypatch.setenv("INGEST_WORKERS", "2")
    monkeypatch.setenv("INGEST_QUEUE_CAPACITY", "1")

    payload = b"Cats purr and like warm places."
    digest = file_hash(payload)
    job_id = database.enqueue(digest, ".txt", MODEL_VERSION, payload, 1)
    assert job_id is not None
    assert database.claim_job(MODEL_VERSION)["id"] == job_id
    assert database.enqueue("another", ".txt", MODEL_VERSION, b"other", 1) is None

    with TestClient(app) as background_client:
        duplicate = background_client.post(
            "/ingest/jobs", files={"upload": ("cats.txt", payload, "text/plain")}
        )
        assert duplicate.status_code == 202
        assert duplicate.json() == {"job_id": job_id}

        deadline = monotonic() + 5
        while monotonic() < deadline:
            response = background_client.get(f"/ingest/jobs/{job_id}")
            assert response.status_code == 200
            job = response.json()
            if job["status"] in {"completed", "failed"}:
                break
            sleep(0.01)
        assert job["status"] == "completed"
        assert database.passage_count(job["file_id"]) == 1
        result = background_client.post("/search", json={"query": "Tell me about cats"})
        assert [row["file_id"] for row in result.json()["results"]] == [job["file_id"]]


def test_image_jobs_and_search_use_separate_index(tmp_path: Path, monkeypatch) -> None:
    database = Database(str(tmp_path / "test.db"))
    encoder = use_test_services(monkeypatch, database)
    monkeypatch.setattr("app.main.uploads_directory", tmp_path)
    monkeypatch.setattr(image_search, "database", database)
    monkeypatch.setattr(image_search, "encoder", encoder)
    monkeypatch.setattr("app.main.image_encoder", encoder)
    monkeypatch.setattr(
        encoder, "encode_image", lambda data, suffix: np.array([[1.0, 0.0]], np.float32),
        raising=False,
    )
    image_search.invalidate()

    jpeg = BytesIO()
    Image.new("RGB", (4, 4)).save(jpeg, format="JPEG")

    with TestClient(app) as background_client:
        text = background_client.post(
            "/ingest", files={"upload": ("cats.txt", b"Cats purr.", "text/plain")},
        ).json()
        jobs = []
        for suffix in ("jpeg", "jpg"):
            response = background_client.post(
                "/ingest/jobs",
                files={"upload": (f"cat.{suffix}", jpeg.getvalue(), "image/jpeg")},
            )
            assert response.status_code == 202
            jobs.append(response.json()["job_id"])
        assert jobs[0] == jobs[1]
        deadline = monotonic() + 5
        while monotonic() < deadline:
            job = background_client.get(f"/ingest/jobs/{jobs[0]}").json()
            if job["status"] in {"completed", "failed"}:
                break
            sleep(0.01)
        assert job["status"] == "completed"

        for endpoint, expected in (("/search", text["file_id"]), ("/search/images", job["file_id"])):
            response = background_client.post(endpoint, json={"query": "cats"})
            assert response.status_code == 200
            assert [result["file_id"] for result in response.json()["results"]] == [expected]

        assert background_client.put(
            f'/files/{job["file_id"]}',
            files={"upload": ("replacement.txt", b"Cats sit in windows.", "text/plain")},
        ).status_code == 200
        assert background_client.get(f"/ingest/jobs/{jobs[0]}").json()["status"] == "removed"
        assert background_client.post("/search/images", json={"query": "cats"}).json()["results"] == []
        results = background_client.post("/search", json={"query": "cats"}).json()["results"]
        assert {result["file_id"] for result in results} == {text["file_id"], job["file_id"]}
    image_search.invalidate()


def test_replace_and_delete_indexed_document(tmp_path: Path, monkeypatch) -> None:
    database = Database(str(tmp_path / "test.db"))
    encoder = use_test_services(monkeypatch, database)
    monkeypatch.setattr(text_search, "cache_capacity", 1)
    encode_query = Mock(wraps=encoder.encode_query)
    monkeypatch.setattr(encoder, "encode_query", encode_query)
    monkeypatch.setattr("app.main.uploads_directory", tmp_path)
    upload = ("cats.txt", b"Cats purr.", "text/plain")
    with TestClient(app) as background_client:
        original = background_client.post("/ingest", files={"upload": upload}).json()
        file_id = original["file_id"]
        path = f"/files/{file_id}"
        old_source = Path(database.get_file(file_id)["path"])
        query = {"query": "What is in the library?"}
        assert background_client.post("/search", json=query).json()["results"][0]["passage"] == "Cats purr."
        assert background_client.post("/search", json=query).json()["results"][0]["passage"] == "Cats purr."
        assert encode_query.call_count == 1
        background_client.post("/search", json={**query, "top_k": 1})
        background_client.post("/search", json=query)
        assert encode_query.call_count == 3

        invalid = background_client.put(path, files={"upload": ("invalid.txt", b"\xff", "text/plain")})
        assert invalid.status_code == 422
        assert background_client.get(path + "/content").content == b"Cats purr."

        replaced = background_client.put(path, files={
            "upload": ("ocean.txt", b"The ocean has waves.", "text/plain"),
        })
        assert replaced.status_code == 200
        assert replaced.json()["file_id"] == file_id
        assert not old_source.exists()
        assert background_client.get(path + "/content").content == b"The ocean has waves."
        assert background_client.post("/search", json=query).json()["results"][0]["passage"] == "The ocean has waves."
        assert encode_query.call_count == 4

        background_client.post("/ingest", files={"upload": upload})
        assert len(background_client.post("/search", json=query).json()["results"]) == 2
        assert encode_query.call_count == 5

        assert background_client.delete(path).status_code == 204
        assert background_client.get(path + "/content").status_code == 404
        assert [row["passage"] for row in background_client.post("/search", json=query).json()["results"]] == [
            "Cats purr."
        ]
        assert encode_query.call_count == 6


def test_pdf_page_mapping_filter_and_category(tmp_path: Path, monkeypatch) -> None:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    database = Database(str(tmp_path / "test.db"))
    use_test_services(monkeypatch, database)
    monkeypatch.setattr("app.main.uploads_directory", tmp_path)
    writer = PdfWriter()
    for text in ("The ocean has waves.", "Cats purr."):
        page = writer.add_blank_page(width=400, height=400)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 30 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    upload = BytesIO()
    writer.write(upload)

    pdf = client.post("/ingest", files={"upload": ("sample.pdf", upload.getvalue(), "application/pdf")})
    assert pdf.status_code == 200, pdf.text
    file_id = pdf.json()["file_id"]
    assert client.post("/ingest", files={"upload": ("note.txt", b"Cats nap.", "text/plain")}).status_code == 200
    result = client.post("/search", json={"query": "cats", "file_type": "pdf", "top_k": 1}).json()["results"][0]
    assert result["file_id"] == file_id
    assert result["page_number"] == 2
    assert result["passage"] == "Cats purr."
    assert client.post("/search", json={"query": "cats", "file_type": "text"}).json()["results"][0]["page_number"] is None
    category = f"/files/{file_id}/category"
    assert client.get(category).json() == {"suggested": "Documents", "category": None}
    assert client.put(category, json={"category": "Course notes"}).status_code == 200
    assert client.get(category).json()["category"] == "Course notes"
    assert client.get("/categories").json() == ["Course notes", "Notes"]
    filtered = client.post("/search", json={"query": "cats", "category": "Course notes"})
    assert {row["file_id"] for row in filtered.json()["results"]} == {file_id}


def test_faiss_ranking_matches_numpy(tmp_path: Path) -> None:
    from app.search import TextSearch

    database = Database(str(tmp_path / "test.db"))
    query = np.array([[0.8, 0.6]], dtype=np.float32)
    matrix = np.array([[0, 1], [0.6, 0.8], [-1, 0], [1, 0]], dtype=np.float32)
    file_ids = []
    for index, embedding in enumerate(matrix):
        file_id, _ = database.add_file(f"{index}.txt", str(index), "text")
        file_ids.append(file_id)
        database.publish_file(file_id, [(None, str(index), 0, embedding.tobytes())], MODEL_VERSION)
    encoder = Mock()
    encoder.encode_query.return_value = query
    results = TextSearch(database, encoder).search("sample", top_k=3)
    scores = matrix @ query[0]
    expected = np.argsort(-scores)[:3]
    assert [result["file_id"] for result in results] == [file_ids[index] for index in expected]
    np.testing.assert_allclose([result["score"] for result in results], scores[expected], atol=1e-6)


def test_existing_document_embeddings_migrate_without_reencoding(tmp_path: Path) -> None:
    from app.search import MODEL_NAME

    database = Database(str(tmp_path / "test.db"))
    file_id, _ = database.add_file("existing.txt", "old", "text")
    vector = np.array([1.0, 0.0], dtype=np.float32).tobytes()
    database.publish_file(file_id, [(None, "Existing passage", 0, vector)], MODEL_NAME)
    job_id = database.enqueue("new", ".txt", MODEL_NAME, b"Queued passage", 64)

    database.migrate_equivalent_model(MODEL_NAME, MODEL_VERSION)

    assert database.is_indexed("existing.txt", "old", MODEL_VERSION)
    assert database.indexed_passages(MODEL_VERSION)[0]["embedding"] == vector
    assert database.claim_job(MODEL_VERSION)["id"] == job_id
    assert database.indexed_passages(MODEL_NAME) == []
