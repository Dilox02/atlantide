import logging
from threading import Lock, Thread

from portalocker.exceptions import LockException

from .engine import StoryEngine
from .preferences import PreferenceStore
from .providers import HTTPEmbedder, HTTPModel
from .storage import VectorIndex, Workspace

logger = logging.getLogger(__name__)
FINAL_STATES = {"complete", "quarantined", "failed"}


def run_engine(workspace, config):
    backends = (config.llm, config.judge, config.embeddings)
    hosted = any(backend and backend.provider == "openai" for backend in backends)
    api_key = PreferenceStore(workspace.directory).load().credential() if hosted else None
    model = HTTPModel(config.llm, api_key=api_key)
    judge = HTTPModel(config.judge, api_key=api_key) if config.judge else model
    embedder = HTTPEmbedder(config.embeddings, api_key=api_key)
    with VectorIndex(workspace.directory, embedder.model_id) as index:
        result = StoryEngine(workspace, index, config, model, embedder, judge).run()
    return result and any(row["status"] == "complete" for row in workspace.jobs(config.run_id))


class GenerationBusy(RuntimeError):
    pass


class BackgroundGenerator:
    def __init__(self):
        self.guard = Lock()
        self.worker = None
        self.active_run = None

    def active(self, directory, run_id):
        with self.guard:
            return bool(self.active_run == (directory, run_id) and self.worker and self.worker.is_alive())

    def launch(self, directory, run_id, *, config=None):
        with self.guard:
            if self.worker and self.worker.is_alive():
                raise GenerationBusy("È già in corso una generazione.")
            with Workspace(directory) as workspace:
                writer = workspace.writer_lock()
                try:
                    writer.acquire()
                except LockException as error:
                    raise GenerationBusy("È già in corso una generazione in questa cartella dati.") from error
                try:
                    if config is not None:
                        workspace.register(config, config.generation.count)
                    if not any(row["status"] not in FINAL_STATES for row in workspace.jobs(run_id)):
                        raise ValueError("Questo run è già terminato.")
                    self.worker = Thread(target=self._work, args=(directory, run_id, writer), daemon=True)
                    self.active_run = directory, run_id
                    self.worker.start()
                except BaseException:
                    writer.release()
                    raise

    @staticmethod
    def _work(directory, run_id, writer):
        try:
            with Workspace(directory) as workspace:
                try:
                    run_engine(workspace, workspace.config(run_id))
                except Exception as error:
                    logger.exception("Generazione interrotta nel run %s", run_id)
                    first = next((row for row in workspace.jobs(run_id) if row["status"] not in FINAL_STATES), None)
                    if first:
                        message = str(error) if isinstance(error, ValueError) else "Il generatore si è interrotto."
                        workspace.status(run_id, first["job_index"], "retryable_error", error=message)
        finally:
            writer.release()
