from collections import OrderedDict
from threading import Lock
from typing import Protocol

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .database import Database


MODEL_NAME = "Snowflake/snowflake-arctic-embed-xs"
CHUNK_SIZE = 250
CHUNK_OVERLAP = 40
MODEL_VERSION = f"{MODEL_NAME}/words-v1-{CHUNK_SIZE}-{CHUNK_OVERLAP}"
DEFAULT_EMBED_BATCH_SIZE = 16


class QueryEncoder(Protocol):
    def encode_query(self, query: str) -> np.ndarray: ...


class TextEncoder:
    def __init__(
        self, model_name: str = MODEL_NAME, batch_size: int = DEFAULT_EMBED_BATCH_SIZE
    ) -> None:
        if batch_size < 1:
            raise ValueError("Embedding batch size must be positive")
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self._model_lock = Lock()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                    )
        return self._model

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        vector = self._get_model().encode(
            [query],
            prompt_name="query",
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)


class VectorSearch:
    def __init__(self, encoder: QueryEncoder, cache_capacity: int = 0) -> None:
        if cache_capacity < 0:
            raise ValueError("Search cache capacity cannot be negative")
        self.encoder = encoder
        self.cache_capacity = cache_capacity
        self._cache: OrderedDict[tuple[str, int, str | None, str | None], list[dict]] = OrderedDict()
        self._index: faiss.IndexIDMap2 | None = None
        self._records: dict[int, dict] = {}
        self._lock = Lock()

    def invalidate(self) -> None:
        with self._lock:
            self._index = None
            self._records = {}
            self._cache.clear()

    def search(
        self, query: str, top_k: int, file_type: str | None = None, category: str | None = None
    ) -> list[dict]:
        key = (query, top_k, file_type, category)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return [result.copy() for result in self._cache[key]]
            if self._index is None:
                records = self._load_records()
                if not records:
                    return []
                self._build_index(records)
            index = self._index
            indexed_records = self._records

        if index is None:
            raise RuntimeError("FAISS index was not initialized")

        query_vector = self.encoder.encode_query(query)
        count = index.ntotal if file_type or category else min(top_k, index.ntotal)
        scores, ids = index.search(query_vector, count)

        results = []
        for score, record_id in zip(scores[0], ids[0], strict=True):
            if record_id == -1:
                continue
            record = indexed_records[int(record_id)]
            if file_type and record["file_type"] != file_type:
                continue
            if category and record["category"] != category:
                continue
            results.append(
                {
                    "file_id": record["file_id"],
                    "path": record["path"],
                    **self._result_details(record),
                    "score": float(score),
                }
            )
            if len(results) == top_k:
                break
        if self.cache_capacity:
            with self._lock:
                if self._index is index:
                    self._cache[key] = [result.copy() for result in results]
                    self._cache.move_to_end(key)
                    if len(self._cache) > self.cache_capacity:
                        self._cache.popitem(last=False)
        return results

    def _load_records(self) -> list[dict]:
        raise NotImplementedError

    def _result_details(self, record: dict) -> dict:
        return {}

    def _build_index(self, records: list[dict]) -> None:
        embeddings = [
            np.frombuffer(record["embedding"], dtype=np.float32)
            for record in records
        ]
        dimension = embeddings[0].size
        if dimension == 0 or any(vector.size != dimension for vector in embeddings):
            raise ValueError("Stored embeddings have inconsistent dimensions")

        vectors = np.vstack(embeddings).astype(np.float32, copy=False)
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        ids = np.asarray([record["id"] for record in records], dtype=np.int64)
        index.add_with_ids(vectors, ids)
        self._index = index
        self._records = {record["id"]: record for record in records}


class TextSearch(VectorSearch):
    def __init__(self, database: Database, encoder: QueryEncoder, cache_capacity: int = 0) -> None:
        super().__init__(encoder, cache_capacity)
        self.database = database

    def _load_records(self) -> list[dict]:
        return self.database.indexed_passages(MODEL_VERSION)

    def _result_details(self, record: dict) -> dict:
        return {"page_number": record["page_number"], "passage": record["passage_text"]}
