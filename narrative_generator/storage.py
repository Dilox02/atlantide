from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import NAMESPACE_URL, uuid5

import portalocker
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from .config import Config
from .domain import TREE_ID_PATTERN, StoryTree, canonical, digest

FINAL_STATES = ("complete", "quarantined", "failed")
SAMPLE_STORIES = Path(__file__).resolve().parent / "samples"


def now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def atomic_stream(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    with atomic_stream(path) as stream:
        stream.write(canonical(data) + "\n")


def tree_data(tree: StoryTree) -> dict:
    return tree.model_dump(mode="json", exclude_unset=False)


class StorySummary(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    tree_id: str = Field(pattern=f"^{TREE_ID_PATTERN}$")
    title: str
    genre: str
    synopsis: str
    height: int = Field(ge=1)
    endings: int = Field(ge=0)

    @classmethod
    def from_tree(cls, tree: StoryTree) -> StorySummary:
        return cls(tree_id=tree.tree_id, title=tree.title, height=tree.height_target,
                   genre=str(tree.seed.model_extra.get("genre") or "").capitalize(),
                   synopsis=str(tree.provenance.model_extra.get("synopsis") or ""),
                   endings=sum(node.status == "terminal" for node in tree.nodes))


class BudgetExhausted(ValueError):
    pass


class Workspace:
    def __init__(self, directory: Path, *, read_only=False):
        self.directory = directory
        self.trees = directory / "trees"
        self.manifests = directory / "manifests"
        self.ledger = directory / "jobs.sqlite"
        self.read_only = read_only

    def __enter__(self):
        if self.read_only:
            self.connection = sqlite3.connect(self.ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=20)
            self.connection.row_factory = sqlite3.Row
            return self
        self.directory.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.ledger, timeout=20)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY, config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs(
                run_id TEXT REFERENCES runs(id), job_index INTEGER, status TEXT NOT NULL,
                tree_id TEXT UNIQUE, error TEXT, updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, job_index)
            );
            CREATE INDEX IF NOT EXISTS jobs_run_status ON jobs(run_id, status);
            CREATE TABLE IF NOT EXISTS checkpoints(
                run_id TEXT, job_index INTEGER, key TEXT, value TEXT NOT NULL,
                PRIMARY KEY(run_id, job_index, key),
                FOREIGN KEY(run_id, job_index) REFERENCES jobs(run_id, job_index)
            );
            CREATE TABLE IF NOT EXISTS requests(
                id INTEGER PRIMARY KEY, run_id TEXT, job_index INTEGER, key TEXT NOT NULL,
                request TEXT NOT NULL, reply TEXT, tokens INTEGER NOT NULL,
                seconds REAL, error TEXT, created_at TEXT NOT NULL,
                FOREIGN KEY(run_id, job_index) REFERENCES jobs(run_id, job_index)
            );
            CREATE INDEX IF NOT EXISTS requests_run_job_key ON requests(run_id, job_index, key, id DESC);
            CREATE TABLE IF NOT EXISTS trees(
                id TEXT PRIMARY KEY, family_id TEXT NOT NULL, content_hash TEXT UNIQUE NOT NULL,
                seed_signature TEXT, plot_hash TEXT, document TEXT NOT NULL, checksum TEXT NOT NULL,
                split TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS trees_plot ON trees(plot_hash);
            CREATE INDEX IF NOT EXISTS trees_seed ON trees(seed_signature);
            CREATE INDEX IF NOT EXISTS trees_pending ON trees(id) WHERE indexed=0;
            CREATE INDEX IF NOT EXISTS trees_published_run ON trees(json_extract(document,'$.provenance.run_id'), id)
                WHERE indexed=1;
            CREATE TABLE IF NOT EXISTS outbox(
                id TEXT PRIMARY KEY, tree_id TEXT NOT NULL REFERENCES trees(id),
                collection TEXT NOT NULL, vector TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS outbox_tree_collection ON outbox(tree_id, collection, id);
        """)
        return self

    def __exit__(self, *_):
        self.connection.close()

    def writer_lock(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        return portalocker.Lock(self.directory / "writer.lock", mode="a", timeout=0, fail_when_locked=True)

    def register(self, config: Config, count: int):
        body = canonical(config.model_dump(mode="json"))
        with self.connection as db:
            db.execute("INSERT OR IGNORE INTO runs VALUES (?, ?)", (config.run_id, body))
            if self.config(config.run_id).model_dump(mode="json") != config.model_dump(mode="json"):
                raise ValueError("Il run esiste con una configurazione diversa")
            db.executemany(
                "INSERT OR IGNORE INTO jobs VALUES (?, ?, 'pending', NULL, NULL, ?)",
                ((config.run_id, index, now()) for index in range(count)),
            )

    def config(self, run_id: str) -> Config:
        row = self.connection.execute("SELECT config FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"Run non trovato: {run_id}")
        return Config.model_validate_json(row["config"])

    def jobs(self, run_id: str, *, limit=-1, offset=0):
        return self.connection.execute(
            "SELECT * FROM jobs WHERE run_id=? ORDER BY job_index LIMIT ? OFFSET ?", (run_id, limit, offset),
        ).fetchall()

    def job_counts(self, run_id: str) -> dict[str, int]:
        return dict(self.connection.execute(
            "SELECT status, COUNT(*) FROM jobs WHERE run_id=? GROUP BY status", (run_id,),
        ))

    def run_seed(self, run_id: str) -> int:
        row = self.connection.execute(
            "SELECT json_extract(config, '$.master_seed') FROM runs WHERE id=?", (run_id,),
        ).fetchone()
        return row[0]

    def next_unfinished(self, run_id: str):
        return self.connection.execute(
            """SELECT job_index FROM jobs WHERE run_id=? AND status NOT IN (?, ?, ?)
               ORDER BY job_index LIMIT 1""",
            (run_id, *FINAL_STATES),
        ).fetchone()

    def web_run_count(self) -> int:
        return self.connection.execute("SELECT COUNT(*) FROM runs WHERE id GLOB 'web_*'").fetchone()[0]

    def web_runs(self, *, limit, offset):
        return self.connection.execute(
            """SELECT run_id, COUNT(*) AS total, SUM(status='complete') AS published
               FROM jobs WHERE run_id GLOB 'web_*' GROUP BY run_id
               ORDER BY MAX(updated_at) DESC, run_id DESC LIMIT ? OFFSET ?""",
            (limit, offset),
        ).fetchall()

    def status(self, run_id, index, status, *, tree_id=None, error=None):
        with self.connection as db:
            db.execute("""UPDATE jobs SET status=?, tree_id=COALESCE(?,tree_id), error=?, updated_at=?
                          WHERE run_id=? AND job_index=?""", (status, tree_id, error, now(), run_id, index))

    def cached(self, run_id, index, key):
        row = self.connection.execute(
            "SELECT value FROM checkpoints WHERE run_id=? AND job_index=? AND key=?", (run_id, index, key)
        ).fetchone()
        return json.loads(row["value"]) if row else None

    def save(self, run_id, index, key, value):
        with self.connection as db:
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?)",
                       (run_id, index, key, canonical(value)))
        return value

    def usage(self, run_id, index) -> tuple[int, int]:
        return tuple(self.connection.execute(
            """SELECT COUNT(*), COALESCE(SUM(tokens),0) FROM requests WHERE run_id=? AND job_index=?""",
            (run_id, index)
        ).fetchone())

    def model_revisions(self, run_id, index) -> list[str]:
        rows = self.connection.execute("""SELECT DISTINCT json_extract(reply,'$.model_revision') AS revision
            FROM requests WHERE run_id=? AND job_index=? AND revision IS NOT NULL ORDER BY revision""",
            (run_id, index)
        )
        return [row["revision"] for row in rows]

    def reserve_request(self, run_id, index, key, request, max_tokens):
        with self.connection as db:
            result = db.execute(
                """INSERT INTO requests(run_id,job_index,key,request,tokens,created_at)
                   VALUES (?,?,?,?,?,?)""",
                (run_id, index, key, canonical(request), max_tokens, now())
            )
        return result.lastrowid

    def finish_request(self, identifier, seconds, reply=None, error=None):
        with self.connection as db:
            db.execute("""UPDATE requests SET reply=?, tokens=COALESCE(?,tokens), seconds=?, error=? WHERE id=?""",
                       (canonical(reply) if reply is not None else None,
                        reply["tokens"] if reply is not None else None, seconds, error, identifier))

    def request_reply(self, run_id, index, key, signature):
        row = self.connection.execute("""SELECT reply FROM requests
            WHERE run_id=? AND job_index=? AND key=? AND request=? AND reply IS NOT NULL
            ORDER BY id DESC LIMIT 1""", (run_id, index, key, canonical(signature))).fetchone()
        return json.loads(row["reply"]) if row else None

    def duplicate(self, content_hash: str, plot_hash: str, seed_signature: str) -> bool:
        return self.connection.execute(
            "SELECT 1 FROM trees WHERE content_hash=? OR plot_hash=? OR seed_signature=? LIMIT 1",
            (content_hash, plot_hash, seed_signature),
        ).fetchone() is not None

    def stage(self, tree: StoryTree, vectors: list[dict], *, content_hash, plot_hash, seed_signature, split):
        document = canonical(tree_data(tree)) + "\n"
        with self.connection as db:
            db.execute("""INSERT INTO trees VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                       (tree.tree_id, tree.family_id, content_hash, seed_signature, plot_hash,
                        document, digest(document), split))
            db.executemany("INSERT INTO outbox VALUES (?, ?, ?, ?, ?)", (
                (point["id"], tree.tree_id, point["collection"], canonical(point["vector"]),
                 canonical(point["payload"])) for point in vectors
            ))

    def stored(self, tree_id):
        return self.connection.execute("SELECT * FROM trees WHERE id=?", (tree_id,)).fetchone()

    def published(self, run_id=None, *, tree_id=None):
        query = "SELECT trees.* FROM trees WHERE indexed=1"
        parameters = []
        if run_id is not None:
            query += " AND json_extract(document,'$.provenance.run_id')=?"
            parameters.append(run_id)
        if tree_id is not None:
            query += " AND id=?"
            parameters.append(tree_id)
        return self.connection.execute(query + " ORDER BY id", parameters)

    def sync(self, index: VectorIndex, *, rebuild=False):
        rows = self.connection.execute("SELECT * FROM trees" if rebuild else "SELECT * FROM trees WHERE indexed=0")
        for row in rows.fetchall():
            points = self.connection.execute(
                "SELECT * FROM outbox WHERE tree_id=? ORDER BY collection,id", (row["id"],)
            )
            for collection, batch in groupby(points, key=itemgetter("collection")):
                index.upsert(collection, [
                    (point["id"], json.loads(point["vector"]), json.loads(point["payload"])) for point in batch
                ])
            with atomic_stream(self.trees / f'{row["id"]}.json') as stream:
                stream.write(row["document"])
            write_json(self.manifests / f'{row["id"]}.json', {
                "tree_id": row["id"], "family_id": row["family_id"], "status": "complete",
                "sha256": row["checksum"], "split": row["split"],
                "summary": StorySummary.from_tree(StoryTree.model_validate_json(row["document"])).model_dump(),
            })
            with self.connection as db:
                db.execute("UPDATE trees SET indexed=1 WHERE id=?", (row["id"],))


class VectorIndex:
    KINDS = ("story_roots_v1", "story_plots_v1", "branch_segments_v1")

    def __init__(self, directory: Path, model_id: str = ""):
        self.directory = directory
        self.model_id = model_id

    def __enter__(self):
        self.client = QdrantClient(path=str(self.directory / "vector_db"))
        self.collections = {item.name for item in self.client.get_collections().collections}
        return self

    def __exit__(self, *_):
        self.client.close()

    def point(self, kind: str, identifier: str, vector: list[float], payload: dict) -> dict:
        model_key = digest(self.model_id)[:16]
        point_id = str(uuid5(NAMESPACE_URL, f"gcnt:{kind}:{model_key}:{identifier}"))
        return {
            "collection": f"{kind}_{model_key}_{len(vector)}",
            "id": point_id,
            "vector": vector,
            "payload": {**payload, "point_id": point_id, "embedding_model_id": self.model_id, "schema_version": "1.0.0"},
        }

    def nearest(self, point: dict, *, parent_id=None, limit=1, exclude_tree=None):
        if point["collection"] not in self.collections:
            return []
        must = []
        must_not = []
        if parent_id is not None:
            must.append(models.FieldCondition(key="parent_id", match=models.MatchValue(value=parent_id)))
        if exclude_tree is not None:
            must_not.append(models.FieldCondition(key="tree_id", match=models.MatchValue(value=exclude_tree)))
        return self.client.query_points(
            point["collection"], query=point["vector"], limit=limit,
            query_filter=models.Filter(must=must, must_not=must_not)
        ).points

    def upsert(self, collection, points):
        if collection not in self.collections:
            self.client.create_collection(
                collection, vectors_config=models.VectorParams(size=len(points[0][1]), distance=models.Distance.COSINE)
            )
            self.collections.add(collection)
        self.client.upsert(
            collection, [models.PointStruct(id=identifier, vector=vector, payload=payload)
                         for identifier, vector, payload in points], wait=True,
        )


class StoryLibrary:
    def __init__(self, directory: Path):
        self.directory = directory

    def read(self, tree_id: str) -> StoryTree:
        if not re.fullmatch(TREE_ID_PATTERN, tree_id):
            raise FileNotFoundError(tree_id)
        path = self.directory / "trees" / f"{tree_id}.json"
        manifest = self.directory / "manifests" / path.name
        if path.is_file() and manifest.is_file():
            document = path.read_bytes()
            metadata = json.loads(manifest.read_bytes())
            if (not isinstance(metadata, dict) or metadata.get("tree_id") != tree_id or metadata.get("status") != "complete"
                    or digest(document.decode("utf-8")) != metadata.get("sha256")):
                raise ValueError("Manifest o checksum non valido")
        else:
            path = SAMPLE_STORIES / path.name
            document = path.read_bytes()
        tree = StoryTree.model_validate_json(document)
        if tree.tree_id != tree_id or tree.provenance.validation_status != "accepted":
            raise ValueError("Identificatore o stato di pubblicazione invalido")
        return tree

    def story_ids(self) -> list[str]:
        manifests = (self.directory / "manifests").glob("*.json")
        return sorted({path.stem for path in manifests} | {path.stem for path in SAMPLE_STORIES.glob("*.json")})

    def stories(self):
        for tree_id in self.story_ids():
            try:
                yield self.read(tree_id)
            except (OSError, ValueError):
                continue

    def summaries(self):
        for tree_id in self.story_ids():
            tree = self.directory / "trees" / f"{tree_id}.json"
            manifest = self.directory / "manifests" / tree.name
            try:
                files = (tree, manifest) if manifest.is_file() else (SAMPLE_STORIES / tree.name,)
                stamps = tuple(path.stat().st_mtime_ns for path in files)
                yield cached_summary(self.directory, tree_id, stamps)
            except (OSError, ValueError, TypeError):
                continue


@lru_cache(maxsize=4096)
def cached_summary(directory: Path, tree_id: str, stamps: tuple[int, ...]) -> StorySummary:
    if len(stamps) == 2 and stamps[0] <= stamps[1]:
        metadata = json.loads((directory / "manifests" / f"{tree_id}.json").read_bytes())
        if isinstance(metadata, dict) and metadata.get("status") == "complete" and metadata.get("tree_id") == tree_id:
            summary = metadata.get("summary")
            if isinstance(summary, dict) and summary.get("tree_id") == tree_id:
                try:
                    return StorySummary.model_validate(summary)
                except ValueError:
                    pass
    return StorySummary.from_tree(StoryLibrary(directory).read(tree_id))
