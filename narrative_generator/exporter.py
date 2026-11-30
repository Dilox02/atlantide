import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import cached_property
from itertools import product
from pathlib import Path

from .domain import MemoryFact, StoryPaths, StoryTree, canonical, digest
from .storage import StoryLibrary, Workspace, atomic_stream, tree_data, write_json

TASKS = ("memory", "causality", "decision", "preference", "planning", "counterfactual")


class StoryBundle:
    def __init__(self, directory: Path):
        self.library = StoryLibrary(directory)
        self.count = 0

    def __iter__(self):
        self.count = 0
        yield '{"format":"atlantide.story_dataset","version":1,"stories":[\n'
        for tree in self.library.stories():
            separator = ",\n" if self.count else ""
            yield separator + canonical(tree_data(tree))
            self.count += 1
        yield "\n]}\n"


def load_token_counter(folder: Path) -> Callable[[str], int]:
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ValueError("Installa tokenizers per usare --ring-tokenizer.") from error

    data = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    try:
        wrapped = data.get("format") == 2
        serialized = data.get("tokenizer") if wrapped else canonical(data)
        tokenizer = Tokenizer.from_str(serialized)
    except Exception as error:
        raise ValueError(f"Tokenizer non valido in {folder}") from error
    if wrapped:
        tokenizer.encode_special_tokens = True
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


class TrainingSamples:
    def __init__(self, tree: StoryTree, split: str):
        self.tree = tree
        self.split = split
        self.paths = StoryPaths(tree)
        self.goals = {goal.id: goal for goal in tree.goals}
        self.outcomes = {(item.leaf_id, item.goal_id): item for item in tree.outcomes}

    @cached_property
    def descendants(self):
        descendants = defaultdict(list)
        for node in self.tree.nodes:
            if not node.children:
                for ancestor in self.paths.path(node.id):
                    descendants[ancestor.id].append(node)
        return descendants

    def sample(self, task, node_id, prompt, *, metadata=None, **targets):
        identity = [self.tree.tree_id, task, node_id, prompt, targets]
        return {
            "sample_id": "s_" + digest(canonical(identity))[:24],
            "family_id": self.tree.family_id, "tree_id": self.tree.tree_id,
            "node_id": node_id, "split": self.split, "task": task,
            "prompt": prompt, **targets, "metadata": metadata or {},
        }

    def memory(self):
        annotations = {}
        for node in self.tree.nodes:
            path = self.paths.path(node.id)
            story = "".join(ancestor.segment for ancestor in path)
            start = len("STORIA: ")
            for ancestor in path[:-1]:
                if ancestor.id not in annotations:
                    facts = [(fact, "annotated") for fact in ancestor.memory
                             if fact.evidence in ancestor.segment and fact.answer in fact.evidence]
                    if not facts and (fact := self.name_recall(ancestor.segment)):
                        facts.append((fact, "named_entity_cloze"))
                    annotations[ancestor.id] = facts
                for fact, method in annotations[ancestor.id]:
                    end = start + ancestor.segment.index(fact.evidence) + len(fact.evidence)
                    yield self.sample(
                        "memory", node.id, f"STORIA: {story}\nDOMANDA: {fact.question}\nRISPOSTA:",
                        target=f" {fact.answer}", metadata={"evidence_node": ancestor.id, "evidence": fact.evidence,
                                                            "evidence_end": end, "context_end": len("STORIA: ") + len(story),
                                                            "memory_distance": node.depth - ancestor.depth, "method": method},
                    )
                start += len(ancestor.segment)

    def name_recall(self, segment: str) -> MemoryFact | None:
        characters = self.tree.seed.model_extra.get("characters", [])
        if not isinstance(characters, list):
            return None
        names = [item["name"] for item in characters
                 if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]]
        for sentence in re.split(r"(?<=[.!?])\s+", segment.strip()):
            if not 20 <= len(sentence) <= 170:
                continue
            for name in names:
                masked, count = re.subn(rf"(?<!\w){re.escape(name)}(?!\w)", "___", sentence)
                if count:
                    return MemoryFact(question=f"Quale nome completa la frase «{masked}»?",
                                      answer=name, evidence=sentence)
        return None

    def causality(self):
        for node in self.tree.nodes:
            if node.parent_id is None:
                continue
            prefix = self.paths.text(node.parent_id)
            yield self.sample(
                "causality", node.parent_id,
                f"STORIA: {prefix}\nAZIONE: {node.incoming_action}\nCONSEGUENZA:",
                target=node.segment, metadata={"child_id": node.id},
            )

    def goal_options(self):
        for node in self.tree.nodes:
            for goal in self.tree.goals:
                labels = {}
                for child in node.children:
                    counts = Counter()
                    for leaf in self.descendants[child]:
                        outcome = self.outcomes.get((leaf.id, goal.id))
                        counts[outcome.label if outcome else "frontier"] += 1
                    labels[child] = counts
                if labels:
                    yield node, goal, labels

    def decision(self):
        for node, goal, labels in self.goal_options():
            prefix = self.paths.text(node.id)
            for child, counts in labels.items():
                if counts["success"]:
                    yield self.sample(
                        "decision", node.id, f"GOAL: {goal.text}\nSTORIA: {prefix}\nDECISIONE:",
                        target=f" {self.paths.nodes[child].incoming_action}",
                        metadata={"goal_id": goal.id, "child_id": child, "descendant_outcomes": dict(counts)},
                    )

    def preference(self):
        for node, goal, labels in self.goal_options():
            # A sampled multi-step subtree alone cannot prove an action impossible.
            positive = [child for child, counts in labels.items() if counts["success"]]
            negative = [child for child, counts in labels.items()
                        if self.paths.nodes[child].status == "terminal" and counts["failure"]]
            for chosen, rejected in product(positive, negative):
                yield self.sample(
                    "preference", node.id,
                    f"GOAL: {goal.text}\nSTORIA: {self.paths.text(node.id)}\nDECISIONE:",
                    chosen=f" {self.paths.nodes[chosen].incoming_action}",
                    rejected=f" {self.paths.nodes[rejected].incoming_action}",
                    metadata={"goal_id": goal.id, "chosen_child": chosen, "rejected_child": rejected,
                              "basis": "verified_reachable_success_vs_terminal_failure"},
                )

    def planning(self):
        for (leaf_id, goal_id), outcome in self.outcomes.items():
            if outcome.label != "success":
                continue
            goal = self.goals[goal_id]
            root, *suffix = self.paths.path(leaf_id)
            yield self.sample(
                "planning", root.id, f"GOAL: {goal.text}\nSTORIA: {root.segment}\nPROSEGUITO:",
                target="".join(node.segment for node in suffix),
                metadata={"goal_id": goal_id, "leaf_id": leaf_id},
            )

    def counterfactual(self):
        for parent in self.tree.nodes:
            for actual_id, alternative_id in product(parent.children, repeat=2):
                if actual_id == alternative_id:
                    continue
                actual, alternative = self.paths.nodes[actual_id], self.paths.nodes[alternative_id]
                yield self.sample(
                    "counterfactual", parent.id,
                    f"STORIA: {self.paths.text(parent.id)}\nAZIONE AVVENUTA: {actual.incoming_action}"
                    f"\nSE INVECE: {alternative.incoming_action}\nCONSEGUENZA:",
                    target=alternative.segment, metadata={"actual": actual_id, "alternative": alternative_id},
                )


def export(workspace: Workspace, run_id: str, tasks: list[str], output: Path,
           token_count: Callable[[str], int] | None = None, cap=128):
    counts = dict.fromkeys(tasks, 0)
    trees = 0
    with ExitStack() as stack:
        streams = {task: stack.enter_context(atomic_stream(output / f"{task}.jsonl")) for task in counts}
        for row in workspace.published(run_id):
            trees += 1
            samples = TrainingSamples(StoryTree.model_validate_json(row["document"]), row["split"])
            for task, stream in streams.items():
                seen = set()
                for sample in getattr(samples, task)():
                    if sample["sample_id"] in seen:
                        continue
                    seen.add(sample["sample_id"])
                    if token_count:
                        sample["metadata"]["token_lengths"] = {
                            key: token_count(sample[key])
                            for key in ("prompt", "target", "chosen", "rejected") if key in sample
                        }
                        if task == "memory":
                            offsets = sample["metadata"]
                            gap = sample["prompt"][offsets["evidence_end"]:offsets["context_end"]]
                            offsets["memory_gap_tokens"] = token_count(gap)
                    stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
                    counts[task] += 1
                    if len(seen) >= cap:
                        break
    write_json(output / "manifest.json", {"run_id": run_id, "trees": trees, "sample_counts": counts})
    return counts
