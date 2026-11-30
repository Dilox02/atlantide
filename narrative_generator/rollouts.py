import json
from collections import defaultdict
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path

from pydantic import Field

from .domain import Record, StoryTree, digest
from .exporter import TrainingSamples
from .storage import Workspace, atomic_stream


class Trace(Record):
    trace_id: str = Field(min_length=1)
    tree_id: str = Field(min_length=1)
    goal_id: str = Field(min_length=1)
    checkpoint: str
    snapshots: dict[str, str]
    path: list[str] = Field(min_length=2)
    episode_id: str | None = None
    trial: int | None = Field(default=None, ge=1)
    new_rule: str | None = None


class RolloutImporter:
    def __init__(self, workspace: Workspace, run_id: str, source: Path):
        self.source = source
        self.trees = {
            row["id"]: (StoryTree.model_validate_json(row["document"]), row["split"])
            for row in workspace.published(run_id)
        }
        self.references = {}

    def reference(self, text: str) -> dict:
        if text in self.references:
            return self.references[text]
        root = self.source.resolve().parent
        path = (root / text).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Artefatto mancante o esterno alla cartella dei rollout: {text}")
        with path.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        reference = {"path": str(path), "sha256": checksum}
        self.references[text] = reference
        return reference

    def collect(self):
        records = []
        seen = set()
        with self.source.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    trace = Trace.model_validate_json(line)
                    if trace.trace_id in seen:
                        raise ValueError("trace_id duplicato")
                    sample, trace_metadata, outcome = self.verify(trace)
                except (OSError, ValueError) as error:
                    raise ValueError(f"Rollout riga {line_number}: {error}") from error
                seen.add(trace.trace_id)
                records.append((trace, sample, trace_metadata, outcome))
        return records

    def verify(self, trace: Trace):
        if trace.tree_id not in self.trees:
            raise ValueError("Albero assente dai racconti pubblicati di questo run")
        if set(trace.snapshots) != {"h", "R", "M"}:
            raise ValueError("Servono esattamente i riferimenti agli snapshot h, R e M")
        tree, split = self.trees[trace.tree_id]
        sample = TrainingSamples(tree, split)
        outcome = sample.outcomes.get((trace.path[-1], trace.goal_id))
        if outcome is None or trace.path != [node.id for node in sample.paths.path(trace.path[-1])]:
            raise ValueError("Percorso terminale o goal non compatibile con l'albero")
        adaptation_fields = (trace.episode_id, trace.trial, trace.new_rule)
        if any(field is not None for field in adaptation_fields) and not (
            trace.episode_id and trace.trial and trace.new_rule in tree.rules
        ):
            raise ValueError("Ogni prova di adattamento richiede episodio, ordine e una regola dell'albero")
        metadata = {
            "trace_id": trace.trace_id, "goal_id": trace.goal_id, "path": trace.path,
            "checkpoint": self.reference(trace.checkpoint),
            "snapshots": {name: self.reference(path) for name, path in trace.snapshots.items()},
            "outcome": outcome.label,
        }
        return sample, metadata, outcome

    def samples(self, records):
        episodes = defaultdict(list)
        for trace, sample, metadata, outcome in records:
            goal = next(goal for goal in sample.tree.goals if goal.id == trace.goal_id)
            text = sample.paths.text(outcome.leaf_id)
            prompt = f"GOAL: {goal.text}\nTRAIETTORIA: {text}\nESITO:"
            target = {"success": "raggiunto", "partial": "parziale", "failure": "mancato", "unknown": "incerto"}[outcome.label]
            yield self.build_sample(
                sample, "introspection", outcome.leaf_id, prompt,
                metadata, f" {target}",
            )
            if outcome.label == "failure":
                correction = self.correction(trace, sample, goal, metadata)
                if correction is not None:
                    yield correction
            if trace.episode_id:
                episodes[trace.tree_id, trace.goal_id, trace.episode_id].append((trace, sample, metadata, outcome))
        for trials in episodes.values():
            yield from self.adaptation(trials)

    def correction(self, trace, sample, goal, metadata):
        prior = sample.paths.nodes[trace.path[-2]]
        positive = next((leaf for leaf in sample.descendants[prior.id]
                         if leaf.id != trace.path[-1]
                         and (result := sample.outcomes.get((leaf.id, goal.id)))
                         and result.label == "success"), None)
        if positive is None:
            return None
        observed = sample.paths.nodes[trace.path[-1]]
        suffix = sample.paths.path(positive.id)[prior.depth + 1:]
        prompt = (f"GOAL: {goal.text}\nSTORIA: {sample.paths.text(prior.id)}"
                  f"\nAZIONE CON ESITO MANCATO: {observed.incoming_action}\nCONTINUAZIONE CORRETTA:")
        return self.build_sample(sample, "self_correction", prior.id, prompt,
                                 {**metadata, "corrected_leaf": positive.id}, "".join(node.segment for node in suffix))

    def adaptation(self, trials):
        trials.sort(key=lambda record: record[0].trial)
        first = trials[0][0]
        same_rule = all(trace.new_rule == first.new_rule for trace, *_ in trials)
        if not same_rule or [trace.trial for trace, *_ in trials] != list(range(1, len(trials) + 1)):
            raise ValueError(f"Regola o ordine delle prove incoerenti nell'episodio {first.episode_id}")
        if len({metadata["checkpoint"]["sha256"] for _, _, metadata, _ in trials}) > 1:
            raise ValueError(f"Checkpoint diversi nell'episodio {first.episode_id}")
        for previous, current in pairwise(trials):
            prior_trace, _, prior_metadata, prior_outcome = previous
            trace, sample, metadata, outcome = current
            if prior_outcome.label != "failure" or outcome.label != "success":
                continue
            goal = next(goal for goal in sample.tree.goals if goal.id == trace.goal_id)
            original = sample.paths.text(prior_trace.path[-1])
            prompt = f"REGOLA: {trace.new_rule}\nGOAL: {goal.text}\nPROVA FALLITA: {original}\nNUOVA PROVA:"
            path = sample.paths.path(outcome.leaf_id)
            yield self.build_sample(
                sample, "adaptation", path[0].id, prompt,
                {**metadata, "episode_id": trace.episode_id, "trial": trace.trial, "previous": prior_metadata},
                "".join(node.segment for node in path[1:]),
            )

    @staticmethod
    def build_sample(sample, task, node_id, prompt, metadata, target):
        result = sample.sample(task, node_id, prompt, metadata=metadata, target=target)
        result["sample_id"] = "s_" + digest(result["sample_id"] + metadata["trace_id"])[:24]
        return result

    def export(self, output: Path):
        records = self.collect()
        count = 0
        with atomic_stream(output) as stream:
            for sample in self.samples(records):
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
        return count
