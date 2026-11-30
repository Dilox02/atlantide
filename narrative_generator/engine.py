from collections import deque
from time import monotonic
from unicodedata import normalize as unicode_normalize

from pydantic import Field, create_model

from .config import Config
from .domain import (
    Event,
    MemoryFact,
    Node,
    Outcome,
    Provenance,
    StorySeed,
    StoryTree,
    apply_events,
    canonical,
    digest,
    has_contrast,
    locate_cuts,
    normalize,
    path_to,
)
from .prompts import (
    BASE_PROMPT,
    BRANCH_PROMPT,
    GOAL_PROMPT,
    JUDGE_PROMPT,
    PROMPT_VERSION,
    SYSTEM,
    BaseDraft,
    Branch,
    Goals,
    OriginalStep,
    Verdict,
)
from .providers import BackendError, Embedder, LocalLLM
from .seeds import integer_seed, sample_seed
from .storage import (
    FINAL_STATES,
    BudgetExhausted,
    VectorIndex,
    Workspace,
    now,
    write_json,
)


class CandidateRejected(ValueError):
    pass


class ModelSession:
    def __init__(self, workspace: Workspace, config: Config, index: int, log):
        self.workspace = workspace
        self.config = config
        self.index = index
        self.log = log

    def remaining(self) -> tuple[int, int]:
        used_calls, used_tokens = self.workspace.usage(self.config.run_id, self.index)
        limits = self.config.generation
        return limits.max_model_calls - used_calls, limits.max_generated_tokens - used_tokens

    def request(self, key, model, schema, instruction, context, *, temperature=None, reserve=0):
        if temperature is None:
            temperature = self.config.generation.judge_temperature
        request_schema = schema.model_json_schema()
        error = None
        for attempt in range(self.config.generation.max_retries + 1):
            prompt = f"{instruction}\n\nContesto JSON:\n{canonical(context)}"
            if error:
                prompt += f"\nCorreggi questo problema nel nuovo JSON: {error}"
            system = SYSTEM
            if not model.config.structured_output:
                system += f"\nSchema: {canonical(request_schema)}"
            args = {
                "system": system, "prompt": prompt,
                "schema": request_schema, "temperature": temperature,
                "seed": integer_seed(self.config.master_seed, self.index, key, attempt),
            }
            signature = {"model": model.config.model, "prompt_version": PROMPT_VERSION, **args}
            run = self.config.run_id
            saved = self.workspace.request_reply(run, self.index, key, signature)
            if saved is None:
                calls, tokens = self.remaining()
                if calls <= reserve or tokens - reserve * 256 < 64:
                    raise BudgetExhausted("Budget di generazione esaurito")
                maximum = min(model.config.max_output_tokens, tokens - reserve * 256)
                request_id = self.workspace.reserve_request(run, self.index, key, signature, maximum)
                start = monotonic()
                self.log(f"[{self.index + 1}] {key} · chiamata {attempt + 1}")
                try:
                    response = model.generate_json(**args, max_tokens=maximum)
                except BackendError as exc:
                    self.workspace.finish_request(request_id, monotonic() - start, error=str(exc))
                    raise
                saved = {**response.data(), "token_limit": maximum}
                self.workspace.finish_request(request_id, monotonic() - start, reply=saved)
            try:
                if saved["finish_reason"] == "length":
                    raise ValueError("Risposta troncata dal limite di token")
                return schema.model_validate_json(saved["content"])
            except ValueError as exc:
                error = str(exc)[:600]
        raise CandidateRejected(f"{key}: {error}")


class StoryEngine:
    def __init__(self, workspace: Workspace, vectors: VectorIndex, config: Config,
                 model: LocalLLM, embedder: Embedder, judge: LocalLLM, log=print):
        self.storage = workspace
        self.vectors = vectors
        self.config = config
        self.model = model
        self.embedder = embedder
        self.judge = judge
        self.log = log
        height = config.generation.height
        self.base_schema = create_model(
            "RaccontoOriginale", __base__=BaseDraft,
            steps=(list[OriginalStep], Field(min_length=height, max_length=height)),
        )

    def run(self):
        self.storage.sync(self.vectors)
        for row in self.storage.jobs(self.config.run_id):
            if row["status"] in FINAL_STATES:
                continue
            index = row["job_index"]
            job = StoryJob(self, index)
            try:
                job.execute()
            except BackendError as error:
                job.status("retryable_error", error=str(error))
                self.log(f"[{index + 1}] {error}")
                return False
        return True


class StoryJob:
    def __init__(self, engine: StoryEngine, index: int):
        self.engine = engine
        self.config = engine.config
        self.limits = self.config.generation
        self.storage = engine.storage
        self.index = index
        self.session = ModelSession(self.storage, self.config, index, engine.log)
        self.tree_id = "tree_" + digest(canonical([self.config.run_id, index]))[:20]

    def status(self, status, **options):
        self.storage.status(self.config.run_id, self.index, status, **options)

    def cached(self, key):
        return self.storage.cached(self.config.run_id, self.index, key)

    def save(self, key, value):
        return self.storage.save(self.config.run_id, self.index, key, value)

    def execute(self):
        if self.storage.stored(self.tree_id):
            self.status("complete", tree_id=self.tree_id)
            return
        errors = []
        for attempt in range(self.limits.max_seed_attempts):
            key = f"seed-{attempt}"
            previous = self.cached(f"{key}/rejection")
            if previous:
                errors.append(previous)
                continue
            try:
                tree, points = self.build(key, attempt, errors[-1:] if errors else [])
            except BudgetExhausted as error:
                errors.append(str(error))
                break
            except ValueError as error:
                errors.append(self.save(f"{key}/rejection", str(error)))
                continue
            self.status("publishing")
            tags = tree.provenance.model_extra
            self.storage.stage(
                tree, points, content_hash=tags["content_hash"], plot_hash=tags["plot_hash"],
                seed_signature=tree.seed.model_extra["seed_signature"], split=family_split(tree.family_id),
            )
            self.storage.sync(self.engine.vectors)
            self.status("complete", tree_id=tree.tree_id)
            self.engine.log(f"[{self.index + 1}] {tree.tree_id} · {tree.title} ({len(tree.nodes)} nodi)")
            return
        write_json(self.storage.directory / "quarantine" / f"{self.tree_id}.json", {
            "tree_id": self.tree_id, "run_id": self.config.run_id, "job_index": self.index, "errors": errors,
        })
        self.status("quarantined", error=errors[-1])
        self.engine.log(f"[{self.index + 1}] In quarantena · {errors[-1]}")

    def build(self, key, attempt, previous_errors):
        seed = sample_seed(self.config.master_seed, self.index, attempt, self.limits.height, self.config.seed_catalog)
        original, text, nodes, cuts, suggestions = self.original_path(key, seed, previous_errors)
        content_hash = digest(normalize(text))
        plot_hash = digest(normalize(original.causal_signature))
        if self.storage.duplicate(content_hash, plot_hash, seed["seed_signature"]):
            raise CandidateRejected("Testo, trama o seme strutturale già pubblicati")
        family = "family_" + content_hash[:24]
        payload = {"tree_id": self.tree_id, "family_id": family, "status": "accepted",
                   "split": family_split(family), "genre": seed["genre"], "theme": seed["theme"],
                   "setting": seed["setting"], "goal_archetype": seed["goal_archetype"]}
        points = self.points(
            f"{key}/root-vectors", [("story_roots_v1", self.tree_id, original.synopsis, payload),
                                    ("story_plots_v1", self.tree_id, original.causal_signature, payload)],
        )
        reviews = [neighbor for point in points for neighbor in self.root_reviews(point)]
        base_path = list(nodes)
        originals = self.points(f"{key}/original-vectors", [self.branch_entry(node, payload)
                                                            for node in nodes.values() if node.parent_id])
        self.status("expanding")
        alternatives = self.expand(key, original, nodes, suggestions, payload, originals)
        self.status("validating")
        goals, outcomes = self.outcomes(key, original, nodes)
        calls, tokens = self.storage.usage(self.config.run_id, self.index)
        tree = StoryTree(
            schema_version="1.0.0",
            tree_id=self.tree_id, family_id=family, language="it", seed=StorySeed.model_validate(seed),
            title=original.title.strip(), height_target=self.limits.height, branching_max=self.limits.branching_max,
            root_id=base_path[0], base_story=text, cut_offsets=cuts, base_path=base_path, rules=original.rules,
            goals=goals, nodes=list(nodes.values()), outcomes=outcomes,
            provenance=Provenance(
                generator_model=self.engine.model.config.model, prompt_version=PROMPT_VERSION,
                run_id=self.config.run_id, validation_status="accepted", timestamp=now(),
                judge_model=self.engine.judge.config.model, embedding_model=self.engine.embedder.model_id,
                content_hash=content_hash, plot_hash=plot_hash,
                requests=calls, generated_tokens=tokens, seed_attempt=attempt,
                model_revisions=self.storage.model_revisions(self.config.run_id, self.index),
                prompt_hash=digest(canonical([SYSTEM, BASE_PROMPT, BRANCH_PROMPT, JUDGE_PROMPT, GOAL_PROMPT])),
                non_negative=original.non_negative, monotonic=original.monotonic,
                contrastive=has_contrast(outcomes), semantic_review=reviews,
                synopsis=original.synopsis, causal_signature=original.causal_signature,
            ),
        )
        return tree, [*points, *originals, *alternatives]

    def points(self, key, items):
        vectors = self.cached(key)
        if vectors is None:
            vectors = self.save(key, self.engine.embedder.encode([item[2] for item in items]))
        return [
            self.engine.vectors.point(
                kind, identifier, vector, {**payload, "content_hash": digest(normalize(text))}
            )
            for (kind, identifier, text, payload), vector in zip(items, vectors, strict=True)
        ]

    def root_reviews(self, point):
        reviews = []
        config = self.config.embeddings
        for match in self.engine.vectors.nearest(point, limit=15, exclude_tree=self.tree_id):
            if match.score >= config.duplicate_similarity:
                raise CandidateRejected(f"Trama semanticamente simile a {match.payload['tree_id']} ({match.score:.3f})")
            if match.score >= config.review_similarity:
                reviews.append({"tree_id": match.payload["tree_id"], "cosine": match.score})
        return reviews

    def original_path(self, key, seed, previous_errors):
        accepted = self.cached(f"{key}/originale-accettato")
        if accepted is not None:
            original = self.engine.base_schema.model_validate(accepted)
            text, nodes, cuts, suggestions = self.build_path(original)
            return original, text, nodes, cuts, suggestions
        error = None
        for repair in range(self.limits.max_retries + 1):
            self.status("generating")
            proposal = self.session.request(
                f"{key}/originale-{repair}", self.engine.model, self.engine.base_schema, BASE_PROMPT,
                {"seed": seed, "height": self.limits.height, "precedente": previous_errors, "correzione": error},
                temperature=self.limits.base_temperature,
            )
            self.status("segmenting")
            try:
                text, nodes, cuts, suggestions = self.build_path(proposal)
                self.verify(f"{key}/verifica-originale-{repair}", {
                    "regole": proposal.rules, "obiettivo": proposal.primary_goal.model_dump(),
                    "segmenti": [node.model_dump() for node in nodes.values()],
                    "alternative": suggestions,
                    "tagli": [{"offset": offset, "prima": text[max(0, offset - 160):offset]}
                              for offset in cuts],
                })
                self.save(f"{key}/originale-accettato", proposal.model_dump())
                return proposal, text, nodes, cuts, suggestions
            except BudgetExhausted:
                raise
            except ValueError as exc:
                error = str(exc)
        raise CandidateRejected(error)

    def build_path(self, original):
        passages = [original.opening, *original.steps]
        prose = [unicode_normalize("NFC", passage.segment.strip()) for passage in passages]
        if any(not segment for segment in prose):
            raise CandidateRejected("La prosa di ogni segmento deve essere presente")
        text = "\n\n".join(prose)
        segments = [prose[0], *("\n\n" + segment for segment in prose[1:])]
        cuts = locate_cuts(text, segments[:-1])
        initial = {item.key: item.value for item in original.initial_state}
        if len(initial) != len(original.initial_state):
            raise CandidateRejected("Chiave duplicata nello stato iniziale")
        if original.primary_goal.goal(1).evaluate(initial)[0] == "unknown":
            raise CandidateRejected("Inizializza tutte le chiavi del goal con il tipo corretto")
        self.check_resources(initial, initial, original)
        nodes = {}
        suggestions = {}
        for depth, (passage, segment) in enumerate(zip(passages, segments, strict=True)):
            last = depth == self.limits.height
            node_id = f"n{depth}"
            parent = nodes[f"n{depth - 1}"] if depth else None
            step = original.steps[depth - 1] if depth else None
            node = self.make_node(
                node_id, parent, segment, step.action if step else None, passage.effects, original,
                "terminal" if last else "decision", "base", initial=initial,
                preconditions=step.preconditions if step else [],
            )
            if not last:
                choice = original.steps[depth].choice
                if normalize(choice.plausible_alternative) == normalize(original.steps[depth].action):
                    raise CandidateRejected("Il bivio deve includere un'azione realmente alternativa")
                node.children.append(f"n{depth + 1}")
                node.model_extra.update(salience=choice.salience)
                suggestions[node_id] = choice.plausible_alternative
            nodes[node_id] = node
        if original.primary_goal.goal(1).evaluate(node.state_after)[0] == "unknown":
            raise CandidateRejected("L'esito originale non rende valutabile l'obiettivo primario")
        return text, nodes, cuts, suggestions

    @staticmethod
    def check_resources(before, after, original):
        for key in set(original.non_negative) | set(original.monotonic):
            old, new = before.get(key), after.get(key)
            if type(new) not in (int, float) or type(old) not in (int, float):
                raise CandidateRejected(f"Risorsa {key} mancante o non numerica")
            if (key in original.non_negative and new < 0) or (key in original.monotonic and new < old):
                raise CandidateRejected(f"Vincolo numerico violato: {key}")

    def make_node(self, identifier, parent, segment, action, effects, original, status, source,
                  *, preconditions, initial=None, **extras):
        before = parent.state_after if parent else initial
        if not segment.strip() or (parent and not (action or "").strip()):
            raise CandidateRejected("Azione o segmento vuoti")
        conditions = [item.condition() for item in preconditions]
        if any(condition.check(before) is not True for condition in conditions):
            raise CandidateRejected(f"Precondizioni non soddisfatte: {action}")
        events = [Event.model_validate(item.model_dump()) for item in effects.changes]
        after = apply_events(before, events)
        self.check_resources(before, after, original)
        memory = [
            MemoryFact.model_validate(item.model_dump()) for item in effects.memory
            if item.evidence in segment and item.answer in item.evidence
            and normalize(item.answer) not in normalize(item.question)
        ]
        return Node(
            id=identifier, parent_id=parent.id if parent else None, depth=parent.depth + 1 if parent else 0,
            status=status, source=source, segment=segment, incoming_action=action, state_before=before,
            state_after=after, events=events, observed_facts=effects.observed_facts, children=[], memory=memory,
            preconditions=[condition.model_dump() for condition in conditions], **extras,
        )

    def verify(self, key, context, *, reserve=0):
        verdict = self.session.request(
            key, self.engine.judge, Verdict, JUDGE_PROMPT, context, reserve=reserve
        )
        if verdict.decision != "accept":
            raise CandidateRejected(f"{verdict.decision}: {'; '.join(verdict.issues)}")

    def expand(self, key, original, nodes, suggestions, payload, originals):
        queued = deque((node_id, 1) for node_id in suggestions)
        points = []
        while queued and len(nodes) < self.limits.max_nodes:
            identifier, slot = queued.popleft()
            parent = nodes[identifier]
            branch_key = f"{key}/ramo-{identifier}-{slot}"
            try:
                result = self.branch(
                    branch_key, original, nodes, parent, suggestions.get(identifier, ""), payload, [*originals, *points]
                )
            except BudgetExhausted:
                break
            if slot + 1 < self.limits.branching_max:
                queued.append((identifier, slot + 1))
            if result is None:
                continue
            child, point = result
            nodes[child.id] = child
            parent.children.append(child.id)
            points.append(point)
            if child.status == "decision":
                queued.append((child.id, 0))
        for node in nodes.values():
            if node.status == "decision" and not node.children:
                node.status = "frontier"
        return points

    def branch(self, key, original, nodes, parent, suggestion, payload, points):
        rejected_key = f"{key}/rifiuto-{digest(BRANCH_PROMPT)[:10]}"
        if self.cached(rejected_key):
            return None
        saved = self.cached(key)
        if saved is not None and "node" in saved:
            return Node.model_validate(saved["node"]), saved["point"]
        siblings = [nodes[identifier] for identifier in parent.children]
        context = {
            "prefisso": "".join(node.segment for node in path_to(nodes, parent.id)), "stato": parent.state_after, "regole": original.rules,
            "azioni_presenti": [child.incoming_action for child in siblings], "alternativa_suggerita": suggestion,
            "prossima_scelta": parent.model_extra.get("next_decision"),
            "livelli_rimasti": self.limits.height - parent.depth,
        }
        error = None
        for retry in range(self.limits.max_retries + 1):
            attempt = f"{key}/{retry}"
            try:
                draft = self.session.request(
                    attempt, self.engine.model, Branch, BRANCH_PROMPT, {**context, "correzione": error},
                    temperature=self.limits.branch_temperature, reserve=1,
                )
                segment = draft.segment
                if not segment[:1].isspace() and not parent.segment[-1:].isspace():
                    segment = "\n\n" + segment
                if parent.depth + 1 == self.limits.height and draft.status != "terminal":
                    raise CandidateRejected("All'ultimo livello serve un finale")
                if draft.status == "decision" and not draft.next_decision.strip():
                    raise CandidateRejected("La nuova scelta deve essere esplicita")
                if (normalize(draft.action) in {normalize(node.incoming_action) for node in siblings}
                        or normalize(segment) in {normalize(node.segment) for node in siblings}):
                    raise CandidateRejected("Il ramo ripete un fratello")
                node = self.make_node(
                    f"n{len(nodes)}", parent, segment, draft.action, draft.effects.as_effects(), original, draft.status,
                    "synthetic", preconditions=draft.preconditions,
                    next_decision=draft.next_decision if draft.status == "decision" else "",
                )
                self.verify(f"{attempt}/verifica", {
                    **context, "candidato": node.model_dump(),
                    "conseguenze_presenti": [child.segment for child in siblings],
                }, reserve=1)
                point = self.branch_point(attempt, node, points, payload)
                self.save(key, {"node": node.model_dump(), "point": point})
                return node, point
            except BudgetExhausted:
                raise
            except ValueError as exc:
                error = str(exc)
        self.save(rejected_key, error)
        return None

    def branch_entry(self, node, payload):
        delta = {name: value for name, value in node.state_after.items()
                 if name not in node.state_before or canonical(node.state_before[name]) != canonical(value)}
        removed = sorted(node.state_before.keys() - node.state_after.keys())
        signature = f"{node.incoming_action}\n{node.segment}\n" + canonical([delta, removed])
        return ("branch_segments_v1", f"{self.tree_id}:{node.id}", signature,
                {**payload, "node_id": node.id, "parent_id": f"{self.tree_id}:{node.parent_id}"})

    def branch_point(self, key, node, accepted, payload):
        point, = self.points(f"{key}/vectors", [self.branch_entry(node, payload)])
        peers = [item for item in accepted if item["payload"]["parent_id"] == point["payload"]["parent_id"]]
        for peer in peers:
            if point["collection"] != peer["collection"]:
                raise BackendError("La dimensione del modello di embedding è cambiata durante il job")
            similarity = sum(left * right for left, right in zip(point["vector"], peer["vector"], strict=True))
            if similarity >= self.config.embeddings.duplicate_similarity:
                raise CandidateRejected(f"Alternativa semanticamente simile a un fratello ({similarity:.3f})")
        neighbors = self.engine.vectors.nearest(point, exclude_tree=self.tree_id)
        if neighbors and neighbors[0].score >= self.config.embeddings.review_similarity:
            point["payload"]["nearest_other_family"] = neighbors[0].payload["family_id"]
            point["payload"]["nearest_cosine"] = neighbors[0].score
        return point

    def outcomes(self, key, original, nodes):
        terminals = [node for node in nodes.values() if node.status == "terminal"]
        goals = [original.primary_goal.goal(1)]
        if len(terminals) > 1:
            try:
                extra = self.session.request(f"{key}/obiettivi", self.engine.model, Goals, GOAL_PROMPT, {
                    "primario": goals[0].model_dump(), "regole": original.rules,
                    "finali": [{"testo": leaf.segment, "stato": leaf.state_after} for leaf in terminals],
                })
            except (BudgetExhausted, CandidateRejected):
                extra = Goals.model_construct(goals=[])
            seen = {normalize(goals[0].text)}
            for item in extra.goals:
                goal = item.goal(len(goals) + 1)
                labels = {goal.evaluate(leaf.state_after)[0] for leaf in terminals}
                if {"success", "failure"} <= labels and normalize(goal.text) not in seen:
                    goals.append(goal)
                    seen.add(normalize(goal.text))
        outcomes = []
        for leaf in terminals:
            for goal in goals:
                label, score = goal.evaluate(leaf.state_after)
                outcomes.append(Outcome(
                    leaf_id=leaf.id, goal_id=goal.id, label=label, score=score,
                    evidence=[] if label == "unknown" else self.goal_evidence(nodes, leaf, goal),
                ))
        return goals, outcomes

    @staticmethod
    def goal_evidence(nodes, leaf, goal):
        found = {condition.path for condition in goal.conditions}
        evidence = [leaf.segment.strip()]
        node = leaf
        while node.parent_id is not None and found:
            changed = found.intersection(event.path for event in node.events)
            if changed and node.segment.strip() not in evidence:
                evidence.append(node.segment.strip())
            found -= changed
            node = nodes[node.parent_id]
        if found and node.segment.strip() not in evidence:
            evidence.append(node.segment.strip())
        return evidence


def family_split(family_id: str) -> str:
    value = int(digest(f"gcnt:split:v1:{family_id}")[:8], 16) / 2**32
    if value < .8:
        return "train"
    return "validation" if value < .9 else "test"
