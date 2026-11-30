import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from portalocker.exceptions import LockException

from .config import DEFAULT_DATA, load_config
from .domain import StoryTree, digest
from .exporter import TASKS, StoryBundle, export, load_token_counter
from .preferences import PreferenceStore
from .service import run_engine
from .storage import VectorIndex, Workspace, atomic_stream, write_json


def parser():
    cli = argparse.ArgumentParser(prog="python -m narrative_generator", description="Generatore italiano di storie ramificate")
    cli.add_argument("--data-dir", type=Path, default=Path(os.getenv("ATLAS_DATA_DIR", DEFAULT_DATA)))
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("init", "generate"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, help="Usa un file YAML al posto delle opzioni salvate")
        command.add_argument("--run-id", help="Identificatore del run")
        command.add_argument("--count", type=int, help="Numero totale di job del run")
    for name in ("resume", "validate", "split", "stats", "export"):
        command = commands.add_parser(name)
        command.add_argument("--run-id", required=True)
        if name == "export":
            command.add_argument("--tasks", default="memory,causality,decision,preference")
            command.add_argument("--output", type=Path)
            command.add_argument("--tokenizer", type=Path, help="Cartella contenente tokenizer.json")
            command.add_argument("--ring-tokenizer", dest="tokenizer", type=Path, help=argparse.SUPPRESS)
    stories = commands.add_parser("export-stories", help="Esporta l'intero archivio e gli obiettivi in JSON")
    stories.add_argument("--output", type=Path, help="File JSON di destinazione")
    rollouts = commands.add_parser("import-rollouts", help="Valida ed esporta tracce di esecuzione esistenti")
    rollouts.add_argument("--run-id", required=True)
    rollouts.add_argument("--input", type=Path, required=True)
    rollouts.add_argument("--output", type=Path)
    for name, action in (("dedup", "audit"), ("index", "rebuild")):
        command = commands.add_parser(name)
        subcommand = command.add_subparsers(dest="operation", required=True).add_parser(action)
        subcommand.add_argument("--run-id", required=True)
    web = commands.add_parser("serve")
    web.add_argument("--port", type=int, default=8765)
    return cli


def validate(workspace, run_id):
    valid = 0
    for row in workspace.published(run_id):
        manifest = json.loads((workspace.manifests / f'{row["id"]}.json').read_text(encoding="utf-8"))
        exported = (workspace.trees / f'{row["id"]}.json').read_bytes().decode("utf-8")
        tree = StoryTree.model_validate_json(exported)
        if (tree.tree_id != row["id"] or manifest["tree_id"] != row["id"] or
                manifest["status"] != "complete" or manifest["split"] != row["split"] or
                digest(exported) != row["checksum"] or manifest["sha256"] != row["checksum"]):
            raise ValueError(f"Checksum o manifest incoerente per {row['id']}")
        valid += 1
    return {"valid": valid}


def report_splits(workspace, run_id):
    result = {}
    for row in workspace.published(run_id):
        entry = result.setdefault(row["family_id"], {"split": row["split"], "trees": []})
        if entry["split"] != row["split"]:
            raise ValueError(f"Famiglia assegnata a più split: {row['family_id']}")
        entry["trees"].append(row["id"])
    path = workspace.directory / "splits" / f"{run_id}.json"
    write_json(path, result)
    return {"path": str(path), "families": dict(Counter(entry["split"] for entry in result.values()))}


def audit(workspace, index, config):
    reviews = []
    for row in workspace.published(config.run_id):
        points = workspace.connection.execute(
            "SELECT * FROM outbox WHERE tree_id=? AND collection NOT LIKE 'branch_segments_v1%'", (row["id"],)
        )
        for point in points:
            query = {"collection": point["collection"], "vector": json.loads(point["vector"])}
            for other in index.nearest(query, limit=15, exclude_tree=row["id"]):
                if other.score >= config.embeddings.review_similarity:
                    reviews.append({"tree": row["id"], "neighbor": other.payload["tree_id"],
                                    "collection": point["collection"], "cosine": other.score,
                                    "split_overlap": row["split"] != other.payload["split"]})
    return {"reviews": reviews}


def statistics(workspace, run_id):
    nodes, themes, settings, labels, plots = (Counter() for _ in range(5))
    for row in workspace.published(run_id):
        tree = StoryTree.model_validate_json(row["document"])
        nodes.update(node.status for node in tree.nodes)
        themes[tree.seed.model_extra.get("theme", "sconosciuto")] += 1
        settings[tree.seed.model_extra.get("setting", "sconosciuto")] += 1
        labels.update(outcome.label for outcome in tree.outcomes)
        plots.update(tree.seed.model_extra.get("mechanisms", []))
    jobs = workspace.job_counts(run_id)
    model = workspace.connection.execute(
        """SELECT COUNT(*),COALESCE(SUM(tokens),0),ROUND(COALESCE(SUM(seconds),0),2)
           FROM requests WHERE run_id=?""", (run_id,)
    ).fetchone()
    return {"jobs": jobs, "nodes": nodes, "themes": themes, "settings": settings,
            "labels": labels, "mechanisms": plots, "model_calls": model[0],
            "generated_tokens": model[1], "model_seconds": model[2]}


def main(argv=None) -> int:
    arguments = parser().parse_args(argv)
    command = arguments.command
    directory = arguments.data_dir.resolve()
    if command == "serve":
        from django.core.management import execute_from_command_line
        os.environ["DJANGO_SETTINGS_MODULE"] = "narrative_generator.web.settings"
        os.environ["ATLAS_DATA_DIR"] = str(directory)
        execute_from_command_line(["atlantide", "runserver", f"127.0.0.1:{arguments.port}", "--noreload"])
        return 0
    try:
        if command == "export-stories":
            path = arguments.output or directory / "exports" / "storie.json"
            bundle = StoryBundle(directory)
            with atomic_stream(path) as output:
                for chunk in bundle:
                    output.write(chunk)
            print(json.dumps({"path": str(path.resolve()), "stories": bundle.count}, ensure_ascii=False))
            return 0
        with Workspace(directory) as workspace:
            if command in {"init", "generate", "resume", "index", "dedup"}:
                with workspace.writer_lock():
                    if command in {"init", "generate"}:
                        config = (load_config(arguments.config) if arguments.config else
                                  PreferenceStore(directory).load().config)
                        if arguments.run_id:
                            config = type(config).model_validate({**config.model_dump(), "run_id": arguments.run_id})
                        count = arguments.count if arguments.count is not None else config.generation.count
                        if count < 1:
                            raise ValueError("--count deve essere positivo")
                        workspace.register(config, count)
                        if command == "init":
                            print(f"{config.run_id}: {count} job registrati")
                            return 0
                    else:
                        config = workspace.config(arguments.run_id)
                    if command in {"generate", "resume"}:
                        return 0 if run_engine(workspace, config) else 1
                    with VectorIndex(directory) as index:
                        if command == "dedup":
                            result = audit(workspace, index, config)
                        else:
                            workspace.sync(index, rebuild=True)
                            result = {"index": str(directory / "vector_db"), "status": "rebuilt"}
            else:
                run_id = arguments.run_id
                workspace.config(run_id)
                if command == "validate":
                    result = validate(workspace, run_id)
                elif command == "split":
                    result = report_splits(workspace, run_id)
                elif command == "stats":
                    result = statistics(workspace, run_id)
                elif command == "import-rollouts":
                    from .rollouts import RolloutImporter

                    path = arguments.output or directory / "exports" / run_id / "rollouts.jsonl"
                    if path.resolve() == arguments.input.resolve():
                        raise ValueError("Usa file distinti per l'ingresso e l'export dei rollout")
                    result = {"path": str(path), "samples": RolloutImporter(workspace, run_id, arguments.input).export(path)}
                else:
                    tasks = list(dict.fromkeys(item.strip() for item in arguments.tasks.split(",")))
                    if any(task not in TASKS for task in tasks):
                        raise ValueError(f"Task disponibili: {', '.join(TASKS)}")
                    token_count = load_token_counter(arguments.tokenizer) if arguments.tokenizer else None
                    path = arguments.output or directory / "exports" / run_id
                    result = {"path": str(path), "samples": export(workspace, run_id, tasks, path, token_count)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (LockException, OSError, ValueError, sqlite3.Error) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
