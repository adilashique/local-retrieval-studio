import logging
import sqlite3
from collections.abc import Callable
from threading import Condition, Thread

from .database import Database


logger = logging.getLogger(__name__)


class IngestionWorkers:
    def __init__(
        self,
        database: Database,
        models: tuple[str, ...],
        process: Callable[[bytes, str, str], dict],
        worker_count: int,
    ) -> None:
        self.database = database
        self.models = models
        self.process = process
        self.condition = Condition()
        self.stopping = False
        self.threads = [
            Thread(target=self.run, name=f"ingestion-{index + 1}")
            for index in range(worker_count)
        ]

    def start(self) -> None:
        self.database.recover_jobs()
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        for thread in self.threads:
            thread.join()

    def wake(self) -> None:
        with self.condition:
            self.condition.notify()

    def run(self) -> None:
        while True:
            try:
                with self.condition:
                    if self.stopping:
                        return
                    job = self.database.claim_job(*self.models)
                    if job is None:
                        self.condition.wait(timeout=1)
                        continue
                try:
                    result = self.process(job["payload"], job["suffix"], job["sha256"])
                except Exception as error:
                    self.database.finish_job(job["id"], None, str(error)[:1000])
                else:
                    self.database.finish_job(job["id"], result["file_id"])
            except sqlite3.Error:
                logger.exception("Could not update the ingestion queue")
                with self.condition:
                    if not self.stopping:
                        self.condition.wait(timeout=1)
