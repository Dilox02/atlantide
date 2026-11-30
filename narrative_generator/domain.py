from __future__ import annotations

import json
import operator
import unicodedata
from collections import defaultdict
from hashlib import sha256
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

TREE_ID_PATTERN = r"[a-zA-Z0-9_-]+"


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def locate_cuts(text: str, anchors: list[str]) -> list[int]:
    cuts = []
    for anchor in anchors:
        start = text.find(anchor)
        end = start + len(anchor)
        if not anchor.strip() or start < 0 or text.find(anchor, start + 1) != -1:
            raise ValueError(f"Citazione assente o ambigua: {anchor!r}")
        if end >= len(text) or (cuts and (start < cuts[-1] or not text[cuts[-1]:end].strip())):
            raise ValueError("Le citazioni devono essere ordinate e interne al testo")
        if end < len(text) and not (text[end - 1].isspace() or text[end].isspace()):
            raise ValueError("Il taglio deve cadere al confine di una parola")
        cuts.append(end)
    return cuts


class Record(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)


class Event(Record):
    op: Literal["set", "add", "remove"]
    path: str = Field(min_length=1)
    value: JsonValue = None


def apply_events(before: dict, events: list[Event]) -> dict:
    state = before.copy()
    for event in events:
        key, value = event.path, event.value
        if event.op != "remove" and "value" not in event.model_fields_set:
            raise ValueError(f"Valore mancante per {event.op} {key}")
        if event.op == "set":
            state[key] = value
        elif event.op == "remove":
            if key not in state:
                raise ValueError(f"Rimozione di una chiave assente: {key}")
            del state[key]
        else:
            previous = state.get(key)
            if type(previous) not in (int, float) or type(value) not in (int, float):
                raise ValueError(f"Delta non numerico: {key}")
            state[key] = previous + value
    canonical(state)
    return state


OPERATORS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "lte": operator.le, "gt": operator.gt, "gte": operator.ge
}


def compatible(left: JsonValue, right: JsonValue) -> bool:
    return type(left) is type(right) or (
        type(left) in (int, float) and type(right) in (int, float)
    )


class Condition(Record):
    path: str = Field(min_length=1)
    op: Literal["eq", "ne", "lt", "lte", "gt", "gte", "contains"]
    value: JsonValue

    def check(self, state: dict) -> bool | None:
        if self.path not in state:
            return None
        current = state[self.path]
        if self.op == "contains":
            if isinstance(current, str) and isinstance(self.value, str):
                return self.value in current
            if isinstance(current, list):
                return any(compatible(item, self.value) and item == self.value for item in current)
            return None
        if not compatible(current, self.value):
            return None
        if self.op not in ("eq", "ne") and type(current) not in (int, float, str):
            return None
        return OPERATORS[self.op](current, self.value)


class Goal(Record):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    conditions: list[Condition] = Field(min_length=1)

    def evaluate(self, state: dict) -> tuple[str, float | None]:
        results = [condition.check(state) for condition in self.conditions]
        if None in results:
            return "unknown", None
        if all(results):
            return "success", 1.0
        if any(results) and self.model_extra.get("scoring") == "fraction":
            return "partial", sum(results) / len(results)
        return "failure", 0.0


class MemoryFact(Record):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class Node(Record):
    id: str = Field(min_length=1)
    parent_id: str | None
    depth: int = Field(ge=0)
    status: Literal["decision", "terminal", "frontier"]
    source: Literal["base", "synthetic"]
    segment: str = Field(min_length=1)
    incoming_action: str | None
    state_before: dict[str, JsonValue]
    state_after: dict[str, JsonValue]
    events: list[Event]
    observed_facts: list[str]
    children: list[str]
    memory: list[MemoryFact] = Field(default_factory=list)


class Outcome(Record):
    leaf_id: str
    goal_id: str
    label: Literal["success", "partial", "failure", "unknown"]
    score: float | None = Field(ge=0, le=1)
    evidence: list[str]


class StorySeed(Record):
    rng_seed: int
    catalog_version: str


class Provenance(Record):
    generator_model: str
    prompt_version: str
    run_id: str
    validation_status: Literal["accepted", "quarantined"]


class StoryTree(Record):
    schema_version: Literal["1.0.0"]
    tree_id: str = Field(pattern=f"^{TREE_ID_PATTERN}$")
    family_id: str = Field(min_length=1)
    language: str = Field(min_length=2)
    seed: StorySeed
    title: str = Field(min_length=1)
    height_target: int = Field(ge=1)
    branching_max: int = Field(ge=2)
    root_id: str
    base_story: str = Field(min_length=1)
    cut_offsets: list[int]
    base_path: list[str]
    rules: list[str]
    goals: list[Goal] = Field(min_length=1)
    nodes: list[Node] = Field(min_length=2)
    outcomes: list[Outcome]
    provenance: Provenance

    @model_validator(mode="after")
    def check_invariants(self) -> StoryTree:
        paths = StoryPaths(self)
        nodes = paths.nodes
        if len(nodes) != len(self.nodes) or self.root_id not in nodes:
            raise ValueError("Radice mancante o ID nodo duplicato")
        children = defaultdict(set)
        for node in self.nodes:
            self._check_node(node, nodes)
            if node.parent_id is not None:
                children[node.parent_id].add(node.id)
        for node in self.nodes:
            if children[node.id] != set(node.children):
                raise ValueError(f"Relazione padre/figli non reciproca: {node.id}")
        self._check_original(paths)
        self._check_outcomes(paths)
        return self

    def _check_node(self, node: Node, nodes: dict[str, Node]) -> None:
        if not node.segment.strip():
            raise ValueError(f"Segmento vuoto: {node.id}")
        if node.id == self.root_id:
            if node.parent_id is not None or node.incoming_action is not None or node.depth != 0:
                raise ValueError("Radice non valida")
        else:
            parent = nodes.get(node.parent_id)
            if parent is None or node.depth != parent.depth + 1 or not (node.incoming_action or "").strip():
                raise ValueError(f"Padre o azione non validi: {node.id}")
            if canonical(node.state_before) != canonical(parent.state_after):
                raise ValueError(f"Discontinuità di stato: {node.id}")
        if (node.depth > self.height_target or len(node.children) > self.branching_max
                or len(node.children) != len(set(node.children))
                or bool(node.children) != (node.status == "decision")
                or (node.depth == self.height_target and node.status != "terminal")):
            raise ValueError(f"Profondità, figli o stato non validi: {node.id}")
        if canonical(apply_events(node.state_before, node.events)) != canonical(node.state_after):
            raise ValueError(f"Eventi incompatibili con lo stato: {node.id}")
        for condition in node.model_extra.get("preconditions", []):
            if Condition.model_validate(condition).check(node.state_before) is not True:
                raise ValueError(f"Precondizione non verificata: {node.id}")
        for key in self.provenance.model_extra.get("non_negative", []):
            before, after = node.state_before.get(key), node.state_after.get(key)
            if any(type(value) not in (int, float) or value < 0 for value in (before, after)):
                raise ValueError(f"Risorsa negativa o non numerica: {node.id}, {key}")
        for key in self.provenance.model_extra.get("monotonic", []):
            before, after = node.state_before.get(key), node.state_after.get(key)
            if type(before) not in (int, float) or type(after) not in (int, float) or before > after:
                raise ValueError(f"Contatore non monotono: {node.id}, {key}")

    def _check_original(self, paths: StoryPaths) -> None:
        if len(self.base_path) != self.height_target + 1 or self.base_path[0] != self.root_id:
            raise ValueError("Altezza o radice del percorso originale non valide")
        end = paths.nodes.get(self.base_path[-1])
        if end is None or end.status != "terminal" or [n.id for n in paths.path(end.id)] != self.base_path:
            raise ValueError("Il percorso originale deve essere connesso e completo")
        if {n.id for n in self.nodes if n.source == "base"} != set(self.base_path):
            raise ValueError("Nodi originali non coerenti con base_path")
        if self.base_story != unicodedata.normalize("NFC", self.base_story):
            raise ValueError("La storia originale deve essere NFC")
        offsets = [0, *self.cut_offsets, len(self.base_story)]
        if len(self.cut_offsets) != self.height_target or offsets != sorted(set(offsets)):
            raise ValueError("Tagli originali non validi")
        segments = [self.base_story[start:end] for start, end in pairwise(offsets)]
        if segments != [paths.nodes[node_id].segment for node_id in self.base_path]:
            raise ValueError("Il percorso non ricostruisce esattamente l'originale")

    def _check_outcomes(self, paths: StoryPaths) -> None:
        goals = {goal.id: goal for goal in self.goals}
        expected = {(node.id, goal_id) for node in self.nodes if node.status == "terminal" for goal_id in goals}
        actual = {(item.leaf_id, item.goal_id) for item in self.outcomes}
        if len(goals) != len(self.goals) or actual != expected or len(actual) != len(self.outcomes):
            raise ValueError("Esiti duplicati, mancanti o assegnati a un nodo non terminale")
        for item in self.outcomes:
            leaf = paths.nodes[item.leaf_id]
            goal = goals[item.goal_id]
            label, score = goal.evaluate(leaf.state_after)
            text = paths.text(leaf.id)
            if ((item.label, item.score) != (label, score)
                    or any(not quote.strip() or quote not in text for quote in item.evidence)
                    or (label != "unknown" and not item.evidence)):
                raise ValueError(f"Esito o citazione non verificabili: {leaf.id}, {goal.id}")
        if self.provenance.model_extra.get("contrastive") and not has_contrast(self.outcomes):
            raise ValueError("Gli obiettivi dichiarati contrastivi non invertono alcun esito")


def has_contrast(outcomes: list[Outcome]) -> bool:
    signatures = defaultdict(set)
    for result in outcomes:
        if result.label in ("success", "failure"):
            signatures[result.goal_id].add((result.leaf_id, result.label))
    for goal_id, labels in signatures.items():
        inverse = {(leaf, "failure" if label == "success" else "success") for leaf, label in labels}
        for other_id, other_labels in signatures.items():
            if goal_id < other_id and {label for _, label in inverse & other_labels} == {"success", "failure"}:
                return True
    return False


def path_to(nodes: dict[str, Node], node_id: str) -> list[Node]:
    current = nodes[node_id]
    path = [current]
    while current.parent_id is not None:
        current = nodes[current.parent_id]
        path.append(current)
    path.reverse()
    return path


class StoryPaths:
    def __init__(self, tree: StoryTree):
        self.nodes = {node.id: node for node in tree.nodes}

    def path(self, node_id: str) -> list[Node]:
        return path_to(self.nodes, node_id)

    def text(self, node_id: str) -> str:
        return "".join(node.segment for node in self.path(node_id))
