import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase as UnitTestCase
from unittest.mock import patch

from django.test import SimpleTestCase

from .config import PACKAGE, Config, Generation
from .domain import StoryPaths, StoryTree, digest, locate_cuts
from .engine import StoryEngine
from .exporter import export
from .prompts import BaseDraft, Branch, Goals, Verdict
from .providers import BackendError, Endpoint, ModelReply
from .rollouts import RolloutImporter
from .storage import StoryLibrary, VectorIndex, Workspace, tree_data, write_json


def demo_tree():
    return StoryTree.model_validate_json((PACKAGE / "samples" / "capo-bruma.json").read_bytes())


def model_effects(node):
    return {
        "changes": [event.model_dump() for event in node.events],
        "observed_facts": node.observed_facts, "memory": [fact.model_dump() for fact in node.memory],
    }


def model_goal(goal):
    return {"text": goal.text, "conditions": [condition.model_dump() for condition in goal.conditions]}


class DemoModel:
    def __init__(self, config, *, fail_after=None):
        self.config = config
        self.calls = []
        self.fail_after = fail_after
        self.tree = demo_tree()
        self.nodes = {item.id: item for item in self.tree.nodes}

    def generate_json(self, *, schema, prompt, **kwargs):
        self.calls.append(schema["title"])
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise BackendError("interruzione simulata")
        title = schema["title"]
        if title == Verdict.__name__:
            result = {"decision": "accept", "issues": []}
        elif title == Goals.__name__:
            result = {"goals": [model_goal(self.tree.goals[1])]}
        elif title == Branch.__name__:
            context = json.loads(prompt.split("Contesto JSON:\n", 1)[1].split("\n", 1)[0])
            relative = {"Avvertire le barche via radio": "n4", "Salire subito alla lanterna": "n5",
                        "Usare l’ultimo messaggio radio": "n6"}
            candidate = self.nodes[relative.get(context["alternativa_suggerita"], "n7")]
            effects = model_effects(candidate)
            effects["updates"] = [{"key": event["path"], "value": event["value"]} for event in effects.pop("changes")]
            result = {"action": candidate.incoming_action, "segment": candidate.segment, "status": candidate.status,
                      "next_decision": candidate.model_extra.get("salience", ""),
                      "preconditions": [], "effects": effects}
        else:
            root, *steps = (self.nodes[identifier] for identifier in self.tree.base_path)
            result = {
                "title": self.tree.title, "synopsis": "Nora affronta la nebbia.",
                "causal_signature": "Spegnimento del faro, soccorso al custode, rientro della barca",
                "rules": self.tree.rules, "primary_goal": model_goal(self.tree.goals[0]),
                "initial_state": [{"key": key, "value": value} for key, value in root.state_before.items()],
                "non_negative": ["messaggi"], "monotonic": [],
                "opening": {"segment": root.segment, "effects": model_effects(root)},
                "steps": [{
                    "choice": {"salience": self.nodes[node.parent_id].model_extra["salience"],
                               "plausible_alternative": self.nodes[self.nodes[node.parent_id].children[1]].incoming_action},
                    "action": node.incoming_action, "segment": node.segment, "preconditions": [],
                    "effects": model_effects(node),
                } for node in steps],
            }
            BaseDraft.model_validate(result)
        return ModelReply(json.dumps(result, ensure_ascii=False), 60, 60, f"request-{len(self.calls)}", "stop", "mock-v1")


class DemoEmbeddings:
    model_id = "mock-v1"

    def encode(self, texts):
        result = []
        for item in texts:
            values = [int(digest(item)[index:index + 2], 16) - 128 for index in range(0, 64, 2)]
            length = hypot(*values)
            result.append([value / length for value in values])
        return result


class DomainTests(UnitTestCase):
    def test_repeated_or_partial_anchors_are_rejected(self):
        self.assertEqual(locate_cuts("Ada attese.\n Elia arrivò.", ["Ada attese."]), [11])
        for anchor in ("Ada", "att", "Ada aspettò."):
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                locate_cuts("Ada attese. Ada partì.", [anchor])

    def test_tree_rejects_mutated_base_and_frontier_outcomes(self):
        source = tree_data(demo_tree())
        altered = {**source, "cut_offsets": [1, *source["cut_offsets"][1:]]}
        invalid_label = {**source, "outcomes": [{**source["outcomes"][0], "leaf_id": "n0"}, *source["outcomes"][1:]]}
        for tree in (altered, invalid_label):
            with self.assertRaises(ValueError):
                StoryTree.model_validate(tree)

    def test_nonlocal_model_is_rejected_without_a_request(self):
        config = Config()
        with self.assertRaises(ValueError):
            Endpoint(config.llm.model_copy(update={"endpoint": "https://example.com/v1"}))


class PipelineTests(UnitTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = Config(generation=Generation(count=1, height=3, branching_max=2,
                                                  max_nodes=7, max_generated_tokens=48_000))
        self.embedding = DemoEmbeddings()

    def engine(self, workspace, index, model, config=None):
        return StoryEngine(workspace, index, config or self.config, model, self.embedding, model,
                           log=lambda *_: None)

    def test_nested_branch_receives_exact_path_to_its_parent(self):
        config = self.config.model_copy(update={
            "generation": self.config.generation.model_copy(update={"max_nodes": 8}),
        })
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            workspace.register(config, 1)
            self.assertTrue(self.engine(workspace, index, DemoModel(config.llm), config).run())
            row = workspace.published(config.run_id).fetchone()
            tree = StoryTree.model_validate_json(row["document"])
            parent = next(node for node in tree.nodes if node.source == "synthetic" and node.children)
            request = workspace.connection.execute(
                "SELECT request FROM requests WHERE key LIKE ? ORDER BY id LIMIT 1", (f"%/ramo-{parent.id}-%",),
            ).fetchone()
            prompt = json.loads(request["request"])["prompt"].split("Contesto JSON:\n", 1)[1].splitlines()[0]
            paths = StoryPaths(tree)
            self.assertEqual(json.loads(prompt)["prefisso"], paths.text(parent.id))
            self.assertEqual(paths.text(parent.id), paths.nodes[tree.root_id].segment + parent.segment)

    def test_partial_resume_dedup_and_export(self):
        first = DemoModel(self.config.llm, fail_after=4)
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            workspace.register(self.config, 1)
            self.assertFalse(self.engine(workspace, index, first).run())
            self.assertEqual(workspace.jobs(self.config.run_id)[0]["status"], "retryable_error")
            self.assertEqual(first.calls, ["RaccontoOriginale", "Verdict", "Branch", "Verdict", "Branch"])

        second = DemoModel(self.config.llm)
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            self.assertTrue(self.engine(workspace, index, second).run())
            self.assertEqual(second.calls, ["Branch", "Verdict", "Branch", "Verdict", "Goals"])
            rows = workspace.published(self.config.run_id).fetchall()
            self.assertEqual(len(rows), 1)
            tree = StoryLibrary(self.directory).read(rows[0]["id"])
            self.assertEqual(tree.base_story, demo_tree().base_story)
            self.assertEqual(len(tree.nodes), 7)
            self.assertTrue(tree.provenance.model_extra["contrastive"])
            with patch.object(StoryTree, "model_validate_json", wraps=StoryTree.model_validate_json) as validate:
                counts = export(workspace, self.config.run_id, ["memory", "causality", "decision", "preference"],
                                self.directory / "exports")
            self.assertEqual(validate.call_count, 1)
            self.assertTrue(all(count > 0 for count in counts.values()))
            self.assertEqual(counts["causality"], 6)
            scenario = self.config.model_copy(update={"run_id": "second"})
            workspace.register(scenario, 1)
            self.engine(workspace, index, DemoModel(self.config.llm), scenario).run()
            self.assertEqual(workspace.jobs("second")[0]["status"], "quarantined")

    def test_restart_replays_the_outbox_without_recalling_model(self):
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            workspace.register(self.config, 1)
            with patch.object(index, "upsert", side_effect=OSError("Sospensione simulata")), self.assertRaises(OSError):
                self.engine(workspace, index, DemoModel(self.config.llm)).run()
            self.assertFalse(workspace.published(self.config.run_id).fetchall())
            first = workspace.connection.execute("SELECT id FROM trees").fetchone()["id"]

        model = DemoModel(self.config.llm)
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            self.engine(workspace, index, model).run()
            self.assertEqual(model.calls, [])
            self.assertEqual(workspace.jobs(self.config.run_id)[0]["status"], "complete")
            counts = [index.client.count(name, exact=True).count for name in sorted(index.collections)]
            with patch.object(index.client, "upsert", wraps=index.client.upsert) as upsert:
                workspace.sync(index, rebuild=True)
            self.assertEqual(upsert.call_count, len(counts))
            self.assertEqual(sum(len(call.args[1]) for call in upsert.call_args_list), sum(counts))
            self.assertEqual(counts, [index.client.count(name, exact=True).count for name in sorted(index.collections)])
            self.assertTrue((workspace.manifests / f"{first}.json").exists())

    def test_rollout_references_and_observed_outcomes(self):
        with Workspace(self.directory) as workspace, VectorIndex(self.directory, self.embedding.model_id) as index:
            workspace.register(self.config, 1)
            self.engine(workspace, index, DemoModel(self.config.llm)).run()
            row = workspace.published(self.config.run_id).fetchone()
            tree = StoryTree.model_validate_json(row["document"])
            checkpoint = self.directory / "checkpoint.bin"
            checkpoint.write_bytes(b"simulato")
            source = self.directory / "traces.jsonl"
            output = self.directory / "rollouts.jsonl"
            negative = next(node for node in tree.nodes if node.incoming_action == "Usare l’ultimo messaggio radio")
            common = {"tree_id": tree.tree_id, "goal_id": "g1", "checkpoint": checkpoint.name,
                      "snapshots": {name: checkpoint.name for name in ("h", "R", "M")},
                      "episode_id": "partita-1", "new_rule": tree.rules[0]}
            traces = [
                {**common, "trace_id": "first", "trial": 1, "path": [*tree.base_path[:-1], negative.id]},
                {**common, "trace_id": "second", "trial": 2, "path": tree.base_path},
            ]
            source.write_text("\n".join(map(json.dumps, traces)), encoding="utf-8")
            importer = RolloutImporter(workspace, self.config.run_id, source)
            with patch.object(workspace, "published", wraps=workspace.published) as published:
                self.assertEqual(importer.export(output), 4)
            published.assert_called_once_with(self.config.run_id, tree_id=tree.tree_id)
            samples = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual({sample["task"] for sample in samples}, {"adaptation", "self_correction", "introspection"})
            self.assertIn("sha256", samples[0]["metadata"]["snapshots"]["h"])


class ReaderTests(SimpleTestCase):
    def test_demo_original_and_nested_alternative(self):
        home = self.client.get("/?storia=capo-bruma")
        self.assertContains(home, "Atlante delle")
        self.assertContains(home, 'data-story="capo-bruma"')
        self.assertContains(home, "Leggi il racconto")
        original = self.client.get("/racconti/capo-bruma/")
        self.assertContains(original, "Storia originale")
        self.assertContains(original, "Mappa delle trame")
        root = self.client.get("/racconti/capo-bruma/trame/n0/")
        self.assertContains(root, "Avvertire le barche via radio")
        self.assertContains(root, '<details class="choice-card">', count=2)
        self.assertContains(root, "Segui questo ramo", count=2)
        self.assertNotContains(root, "choice-wire")
        branch = self.client.get("/racconti/capo-bruma/trame/n4/")
        self.assertContains(branch, "Raggiungere il peschereccio sulla navetta")
        leaf = self.client.get("/racconti/capo-bruma/trame/n7/")
        self.assertContains(leaf, "Esito del percorso")
        self.assertContains(leaf, "Raggiunto")
        self.assertContains(leaf, "Mancato")
        self.assertNotContains(leaf, "Nora accese la lampada.")
        self.assertEqual(self.client.get("/racconti/capo-bruma/trame/sconosciuta/").status_code, 404)


class OptionsTests(SimpleTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        scope = self.settings(DATA_DIR=self.directory)
        scope.enable()
        self.addCleanup(scope.disable)

    def submit(self, **changes):
        from .preferences import PreferenceStore
        from .web.forms import OptionsForm

        fields = OptionsForm(PreferenceStore(self.directory).load()).initial
        return self.client.post("/opzioni/", {**fields, **changes})

    def test_local_options_are_used_by_a_new_cli_run(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from .__main__ import main
        from .preferences import PreferenceStore

        invalid = self.submit(local_endpoint="https://example.com/v1")
        self.assertContains(invalid, "Inserisci un endpoint HTTP(S) locale", status_code=400)
        self.assertFalse((self.directory / "options.json").exists())
        valid = self.submit(local_endpoint="http://localhost:3210/v1", count=2, height=4, base_temperature=.55)
        self.assertRedirects(valid, "/opzioni/?salvate=1")
        reopened = PreferenceStore(self.directory).load()
        self.assertEqual(reopened.config.llm.endpoint, "http://localhost:3210/v1")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["--data-dir", str(self.directory), "init", "--run-id", "web_test"]), 0)
        with Workspace(self.directory) as workspace:
            generation = workspace.config("web_test").generation
            self.assertEqual(len(workspace.jobs("web_test")), 2)
            self.assertEqual((generation.height, generation.base_temperature), (4, .55))

    def test_api_key_is_private_masked_and_removable(self):
        from stat import S_IMODE

        from django.test import Client

        from .preferences import PreferenceStore

        secret = "sk-test-atlantide-not-a-real-key"
        self.assertEqual(Client(enforce_csrf_checks=True).post("/opzioni/").status_code, 403)
        self.assertRedirects(self.submit(provider="openai", api_key=secret), "/opzioni/?salvate=1")
        store = PreferenceStore(self.directory)
        self.assertEqual(S_IMODE(store.path.stat().st_mode), 0o600)
        self.assertEqual(store.load().api_key.get_secret_value(), secret)
        self.assertNotContains(self.client.get("/opzioni/"), secret)
        self.assertNotIn(secret, store.load().config.model_dump_json())
        self.assertRedirects(self.submit(remove_api_key=True), "/opzioni/?salvate=1")
        self.assertIsNone(store.load().api_key)

    def test_hosted_adapter_puts_key_only_in_official_request_header(self):
        from .config import OPENAI_ENDPOINT, OPENAI_MODEL, Backend
        from .providers import HTTPModel

        secret = "sk-test-request"
        backend = Backend(provider="openai", endpoint=OPENAI_ENDPOINT, model=OPENAI_MODEL)
        model = HTTPModel(backend, api_key=secret)
        with patch.object(model, "post", return_value={
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
        }) as post:
            model.generate_json(system="JSON", prompt="Test", schema={"type": "object"}, seed=42,
                                temperature=.1, max_tokens=128)
        route, payload = post.call_args.args
        self.assertEqual(route, "/chat/completions")
        self.assertEqual(payload["max_completion_tokens"], 128)
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertNotIn(secret, json.dumps(payload))
        self.assertEqual(model.headers["Authorization"], f"Bearer {secret}")
        self.assertNotIn("Authorization", Endpoint(Config().llm, api_key=secret).headers)
        with self.assertRaises(ValueError):
            HTTPModel(backend.model_copy(update={"endpoint": "https://example.com/v1"}), api_key=secret)

    def test_catalog_updates_new_seed_snapshots(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from .__main__ import main
        from .preferences import PreferenceStore
        from .seeds import sample_seed
        from .web.forms import SeedCatalogForm

        store = PreferenceStore(self.directory)
        catalog_url = "/opzioni/categorie/"
        fields = SeedCatalogForm(store.load()).initial
        self.assertContains(self.client.get(catalog_url), "villaggio lagunare")
        self.assertContains(self.client.post(catalog_url, {**fields, "theme": "viaggio\n Viaggio"}),
                            "Rimuovi le voci duplicate.", status_code=400)
        self.assertContains(self.client.post(catalog_url, {**fields, "names": "Nora"}),
                            "Aggiungi abbastanza nomi diversi", status_code=400)
        edited = {**fields, "theme": "Soccorso", "setting": "Atlantide", "mechanisms": "marea",
                  "names": "Eco", "traits": "Prudente", "character_counts": "1"}
        response = self.client.post(catalog_url, edited)
        self.assertRedirects(response, catalog_url + "?salvate=1")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["--data-dir", str(self.directory), "init", "--count", "1", "--run-id", "dal_catalogo"]), 0)
        with Workspace(self.directory) as workspace:
            config = workspace.config("dal_catalogo")
        self.assertEqual(config.seed_catalog.theme, ["Soccorso"])
        seed = sample_seed(42, 0, 0, 3, config.seed_catalog)
        self.assertEqual((seed["theme"], seed["setting"], seed["characters"][0]["name"]), ("Soccorso", "Atlantide", "Eco"))
        self.assertEqual(seed["mechanisms"], ["marea"])
        self.assertEqual(sample_seed(42, 0, 0, 3)["rng_seed"], 1754584547)

    def test_generation_publishes_a_new_point_on_the_map(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from .__main__ import main
        from .preferences import Preferences, PreferenceStore
        from .service import BackgroundGenerator

        config = Config(generation=Generation(height=3, branching_max=2, max_nodes=7))
        PreferenceStore(self.directory).save(Preferences(config=config))
        generator = BackgroundGenerator()

        def run_with_fixtures(workspace, run):
            model = DemoModel(run.llm)
            embeddings = DemoEmbeddings()
            with VectorIndex(workspace.directory, embeddings.model_id) as index:
                StoryEngine(workspace, index, run, model, embeddings, model, log=lambda *_: None).run()

        with patch("narrative_generator.web.views.generator", generator), patch(
            "narrative_generator.service.run_engine", side_effect=run_with_fixtures,
        ):
            response = self.client.post("/generazione/", {"count": 1, "master_seed": 21})
            self.assertEqual(response.status_code, 302)
            generator.worker.join(timeout=3)
            self.assertFalse(generator.worker.is_alive())
        status = self.client.get(response.url + "stato/").json()
        self.assertEqual((status["finished"], status["total"], status["seed"]), (1, 1, 21))
        self.assertEqual(status["jobs"][0]["label"], "Pubblicato")
        self.assertContains(self.client.get("/"), 'class="story-star"', count=2)
        published = status["jobs"][0]["url"]
        self.assertContains(self.client.get(published), "Storia originale")
        download = self.client.get("/racconti/esporta/")
        self.assertEqual(download["Content-Disposition"], 'attachment; filename="atlantide-storie.json"')
        self.assertTrue(download.streaming)
        bundle = json.loads(b"".join(download.streaming_content))
        self.assertEqual(len(bundle["stories"]), 2)
        for story in bundle["stories"]:
            tree = StoryTree.model_validate(story)
            self.assertTrue(tree.goals and tree.outcomes)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["--data-dir", str(self.directory), "export-stories"]), 0)
        self.assertEqual(json.loads((self.directory / "exports/storie.json").read_text(encoding="utf-8")), bundle)

    def test_archive_paginates_and_searches_beyond_the_current_page(self):
        original = demo_tree()
        with Workspace(self.directory) as workspace, VectorIndex(self.directory) as index:
            for number in range(1, 51):
                tree = original.model_copy(update={
                    "tree_id": f"serie-{number:02}", "title": f"Racconto {number:02}",
                })
                workspace.stage(tree, [], content_hash=digest(tree.tree_id), plot_hash=None, seed_signature=None,
                                split="validation")
            workspace.sync(index)
        legacy = self.directory / "manifests/serie-50.json"
        metadata = json.loads(legacy.read_bytes())
        del metadata["summary"]
        write_json(legacy, metadata)

        with patch.object(StoryLibrary, "read", autospec=True, side_effect=StoryLibrary.read) as full_read:
            first = self.client.get("/")
        self.assertEqual({call.args[1] for call in full_read.call_args_list}, {"capo-bruma", "serie-50"})
        self.assertContains(first, "Pagina 1 di 3")
        self.assertContains(first, 'class="story-star"', count=24)
        self.assertNotContains(first, 'data-story="serie-37"')
        with patch.object(StoryLibrary, "read", side_effect=AssertionError("Un albero è stato riletto.")):
            second = self.client.get("/?storia=serie-37")
            self.assertContains(second, "Pagina 2 di 3")
            self.assertContains(second, '<h2 id="preview-title">Racconto 37</h2>', html=True)
            self.assertContains(second, 'class="story-star"', count=24)
            last = self.client.get("/racconti/?q=RACCONTO&page=3")
            self.assertContains(last, "Pagina 3 di 3")
            self.assertContains(last, "Racconto 50")
            self.assertContains(last, '?q=RACCONTO&amp;page=2')
            self.assertNotContains(last, "Racconto 01")
            found = self.client.get("/?q=racconto+50")
            self.assertContains(found, 'class="story-star"', count=1)
            self.assertContains(found, 'data-story="serie-50"')
            empty = self.client.get("/?q=nessuna+corrispondenza")
            self.assertContains(empty, "Nessun racconto trovato.")
            self.assertContains(empty, "Azzera ricerca")

    def test_run_status_paginates_jobs_but_counts_the_entire_run(self):
        run_id = "web_many"
        with Workspace(self.directory) as workspace:
            config = Config(run_id=run_id, master_seed=23)
            workspace.register(config, 60)
            for index in range(27):
                workspace.status(run_id, index, "complete")
            for index in range(11):
                workspace.register(config.model_copy(update={"run_id": f"web_history_{index:02}"}), 1)
        second = self.client.get(f"/generazione/{run_id}/stato/?page=2").json()
        self.assertEqual((second["page"], second["pages"], second["total"], second["finished"]), (2, 3, 60, 27))
        self.assertEqual((second["jobs"][0]["number"], second["jobs"][-1]["number"]), (26, 50))
        final = self.client.get(f"/generazione/{run_id}/?page=3")
        self.assertContains(final, "Racconto 51")
        self.assertNotContains(final, "Racconto 50")
        self.assertContains(final, "27 di 60 racconti elaborati")
        history = self.client.get("/generazione/?page=2")
        self.assertContains(history, "Pagina 2 di 2")
        self.assertContains(history, "web_history_00")
        self.assertContains(history, run_id)
