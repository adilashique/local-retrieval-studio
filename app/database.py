import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


class FileBusyError(Exception):
    pass


SUGGESTED_CATEGORY_SQL = (
    "CASE f.file_type WHEN 'pdf' THEN 'Documents' WHEN 'text' THEN 'Notes' ELSE 'Photographs' END"
)


class Database:
    def __init__(self, path: str = "data/retrieval.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL").fetchone()
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL UNIQUE,
                    sha256 TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    model_version TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER NOT NULL,
                    page_number INTEGER,
                    passage_text TEXT NOT NULL,
                    passage_index INTEGER NOT NULL,
                    embedding BLOB,
                    model_version TEXT,
                    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS passages_file_index
                ON passages(file_id);

                CREATE TABLE IF NOT EXISTS image_embeddings (
                    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS file_categories (
                    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
                    category TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id INTEGER PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    suffix TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    payload BLOB,
                    status TEXT NOT NULL DEFAULT 'queued',
                    file_id INTEGER REFERENCES files(id),
                    error TEXT,
                    UNIQUE (sha256, suffix, model_version)
                );

                CREATE INDEX IF NOT EXISTS ingestion_jobs_status_index
                ON ingestion_jobs(status, id);
                """
            )
            file_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(files)")
            }
            if "model_version" not in file_columns:
                connection.execute("ALTER TABLE files ADD COLUMN model_version TEXT")

            passage_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(passages)")
            }
            if "embedding" not in passage_columns:
                connection.execute("ALTER TABLE passages ADD COLUMN embedding BLOB")
            if "model_version" not in passage_columns:
                connection.execute(
                    "ALTER TABLE passages ADD COLUMN model_version TEXT"
                )

    def enqueue(self, digest: str, suffix: str, model: str, payload: bytes, capacity: int) -> int | None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT id, status FROM ingestion_jobs WHERE sha256 = ? AND suffix = ? AND model_version = ?",
                (digest, suffix, model),
            ).fetchone()
            if existing and existing["status"] not in {"failed", "removed"}:
                return existing["id"]
            pending = connection.execute(
                "SELECT COUNT(*) FROM ingestion_jobs WHERE status IN ('queued', 'running')"
            ).fetchone()[0]
            if pending >= capacity:
                return None
            if existing:
                connection.execute(
                    "UPDATE ingestion_jobs SET status = 'queued', payload = ?, error = NULL WHERE id = ?",
                    (payload, existing["id"]),
                )
                return existing["id"]
            cursor = connection.execute(
                "INSERT INTO ingestion_jobs(sha256, suffix, model_version, payload) VALUES (?, ?, ?, ?)",
                (digest, suffix, model, payload),
            )
            return cursor.lastrowid

    def recover_jobs(self) -> None:
        with self.connect() as connection:
            connection.execute("UPDATE ingestion_jobs SET status = 'queued' WHERE status = 'running'")

    def claim_job(self, model: str, *other_models: str) -> sqlite3.Row | None:
        models = (model, *other_models)
        placeholders = ", ".join("?" for _ in models)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                "SELECT id, sha256, suffix, payload FROM ingestion_jobs "
                f"WHERE status = 'queued' AND model_version IN ({placeholders}) ORDER BY id LIMIT 1",
                models,
            ).fetchone()
            if job:
                connection.execute(
                    "UPDATE ingestion_jobs SET status = 'running' WHERE id = ?", (job["id"],)
                )
            return job

    def finish_job(self, job_id: int, file_id: int | None, error: str | None = None) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE ingestion_jobs SET status = ?, file_id = ?, error = ?, payload = NULL WHERE id = ?",
                ("failed" if error is not None else "completed", file_id, error, job_id),
            )

    def get_job(self, job_id: int) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id, sha256, status, file_id, error FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return dict(row) if row else None

    def add_file(self, path: str, sha256: str, file_type: str) -> tuple[int, bool]:
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT id FROM files WHERE path = ?", (path,)
            ).fetchone()
            if existing:
                connection.execute(
                    """
                    UPDATE files
                    SET sha256 = ?, file_type = ?, status = 'queued',
                        error = NULL, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (sha256, file_type, existing["id"]),
                )
                return existing["id"], False

            cursor = connection.execute(
                """
                INSERT INTO files (path, sha256, file_type)
                VALUES (?, ?, ?)
                """,
                (path, sha256, file_type),
            )
            file_id = cursor.lastrowid
            if file_id is None:
                raise RuntimeError("SQLite did not return an ID for the new file")
            return file_id, True

    def publish_file(
        self,
        file_id: int,
        passages: Iterable[tuple[int | None, str, int, bytes]],
        model_version: str,
        image_embedding: bytes | None = None,
        replacement: tuple[str, str, str] | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if replacement is not None:
                self._retire_jobs(connection, file_id)
                connection.execute(
                    "UPDATE files SET path = ?, sha256 = ?, file_type = ? WHERE id = ?",
                    (*replacement, file_id),
                )
            connection.execute("DELETE FROM passages WHERE file_id = ?", (file_id,))
            connection.execute("DELETE FROM image_embeddings WHERE file_id = ?", (file_id,))
            connection.executemany(
                """
                INSERT INTO passages (
                    file_id, page_number, passage_text, passage_index,
                    embedding, model_version
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    (file_id, page_number, text, index, embedding, model_version)
                    for page_number, text, index, embedding in passages
                ),
            )
            if image_embedding is not None:
                connection.execute(
                    "INSERT INTO image_embeddings(file_id, embedding) VALUES (?, ?)",
                    (file_id, image_embedding),
                )
            connection.execute(
                """
                UPDATE files
                SET status = 'completed', model_version = ?, error = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (model_version, file_id),
            )

    def _retire_jobs(self, connection: sqlite3.Connection, file_id: int) -> None:
        record = connection.execute(
            "SELECT path, sha256 FROM files WHERE id = ?", (file_id,)
        ).fetchone()
        suffix = Path(record["path"]).suffix
        if connection.execute(
            "SELECT 1 FROM ingestion_jobs WHERE sha256 = ? AND suffix = ? "
            "AND status IN ('queued', 'running')",
            (record["sha256"], suffix),
        ).fetchone():
            raise FileBusyError("The file still has an active ingestion job")
        connection.execute(
            "UPDATE ingestion_jobs SET status = 'removed', file_id = NULL, error = NULL, payload = NULL "
            "WHERE file_id = ? OR (sha256 = ? AND suffix = ?)",
            (file_id, record["sha256"], suffix),
        )

    def delete_file(self, file_id: int) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._retire_jobs(connection, file_id)
            connection.execute("DELETE FROM passages WHERE file_id = ?", (file_id,))
            connection.execute("DELETE FROM image_embeddings WHERE file_id = ?", (file_id,))
            connection.execute("DELETE FROM file_categories WHERE file_id = ?", (file_id,))
            connection.execute("DELETE FROM files WHERE id = ?", (file_id,))

    def migrate_equivalent_model(self, old: str, new: str) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for table in ("files", "passages"):
                connection.execute(f"UPDATE {table} SET model_version = ? WHERE model_version = ?", (new, old))
            # Keep the newer job if a previously interrupted migration already created it.
            connection.execute(
                "UPDATE OR IGNORE ingestion_jobs SET model_version = ? WHERE model_version = ?", (new, old)
            )
            connection.execute(
                "UPDATE ingestion_jobs SET status = 'removed', payload = NULL "
                "WHERE model_version = ? AND status IN ('queued', 'running')", (old,)
            )

    def category_for(self, file_id: int) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT category FROM file_categories WHERE file_id = ?", (file_id,)
            ).fetchone()
            return row[0] if row else None

    def set_category(self, file_id: int, category: str) -> bool:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO file_categories(file_id, category) "
                "SELECT id, ? FROM files WHERE id = ? AND status = 'completed' "
                "ON CONFLICT(file_id) DO UPDATE SET category = excluded.category",
                (category, file_id),
            )
            return cursor.rowcount > 0

    def list_categories(self) -> list[str]:
        with self.connect() as connection:
            return [row[0] for row in connection.execute(
                f"SELECT DISTINCT COALESCE(c.category, {SUGGESTED_CATEGORY_SQL}) AS category "
                "FROM files f LEFT JOIN file_categories c ON c.file_id = f.id "
                "WHERE f.status = 'completed' ORDER BY category"
            )]

    def is_indexed(self, path: str, sha256: str, model_version: str) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM files
                WHERE path = ? AND sha256 = ? AND status = 'completed'
                    AND model_version = ?
                """,
                (path, sha256, model_version),
            ).fetchone()
            return row is not None

    def file_id_for_path(self, path: str) -> int | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM files WHERE path = ?", (path,)
            ).fetchone()
            return row["id"] if row else None

    def passage_count(self, file_id: int) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM passages WHERE file_id = ?",
                (file_id,),
            ).fetchone()
            return row["count"]

    def fail_file(self, file_id: int, error: str) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE files
                SET status = 'failed', model_version = NULL, error = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (error[:1000], file_id),
            )

    def get_file(self, file_id: int) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id, path, sha256, file_type, status FROM files WHERE id = ?", (file_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_files(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, path, sha256, file_type, status, model_version, error,
                       created_at, updated_at
                FROM files
                ORDER BY id
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def list_passages(self, file_id: int) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, page_number, passage_text, passage_index
                FROM passages
                WHERE file_id = ?
                ORDER BY passage_index
                """,
                (file_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def indexed_passages(self, model_version: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT p.id, p.file_id, f.path, f.file_type, p.page_number,
                       p.passage_text, p.embedding,
                       COALESCE(c.category, {SUGGESTED_CATEGORY_SQL}) AS category
                FROM passages AS p
                JOIN files AS f ON f.id = p.file_id
                LEFT JOIN file_categories AS c ON c.file_id = f.id
                WHERE f.status = 'completed'
                    AND f.model_version = ?
                    AND p.model_version = ?
                    AND p.embedding IS NOT NULL
                ORDER BY p.id
                """,
                (model_version, model_version),
            ).fetchall()
            return [dict(row) for row in rows]

    def indexed_images(self, model_version: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT f.id, f.id AS file_id, f.path, i.embedding, "
                f"COALESCE(c.category, {SUGGESTED_CATEGORY_SQL}) AS category "
                "FROM image_embeddings AS i JOIN files AS f ON i.file_id = f.id "
                "LEFT JOIN file_categories AS c ON c.file_id = f.id "
                "WHERE f.status = 'completed' AND f.model_version = ? ORDER BY f.id",
                (model_version,),
            )
            return [dict(row) for row in rows]
