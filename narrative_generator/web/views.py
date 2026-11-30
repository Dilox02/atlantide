from secrets import randbelow, token_hex

from django.conf import settings
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.decorators import method_decorator
from django.views import View
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from portalocker.exceptions import LockException

from narrative_generator.domain import StoryPaths
from narrative_generator.exporter import story_bundle
from narrative_generator.preferences import PreferenceStore
from narrative_generator.service import (
    FINAL_STATES,
    BackgroundGenerator,
    GenerationBusy,
)
from narrative_generator.storage import StoryLibrary, Workspace

from .forms import GenerationForm, OptionsForm, SeedCatalogForm

DEMO_ID = "capo-bruma"
LABELS = {"success": "Raggiunto", "failure": "Mancato", "partial": "Parziale", "unknown": "Incerto"}
JOB_LABELS = {
    "pending": "In attesa", "generating": "Scrittura dell’originale", "segmenting": "Individuazione dei bivi",
    "expanding": "Scrittura delle alternative", "validating": "Verifica", "publishing": "Pubblicazione",
    "complete": "Pubblicato", "quarantined": "Scartato in verifica", "failed": "Fallito",
    "retryable_error": "Da riprendere",
}
generator = BackgroundGenerator()


class Reader:
    def __init__(self, tree, selected):
        self.tree = tree
        self.paths = StoryPaths(tree)
        self.original = selected is None
        self.active = self.paths.nodes.get(selected or tree.base_path[-1])
        if self.active is None:
            raise Http404("Trama non trovata")
        self.path = self.paths.path(self.active.id)
        self.path_ids = {node.id for node in self.path}
        self.original_url = reverse("story", args=[tree.tree_id])
        self.choices = [self.choice(self.paths.nodes[node]) for node in self.active.children]
        goals = {goal.id: goal.text for goal in tree.goals}
        self.results = [
            {"goal": goals[item.goal_id], "label": LABELS[item.label], "status": item.label}
            for item in tree.outcomes if item.leaf_id == self.active.id
        ]

    def node_url(self, node, *, anchor="lettura"):
        return reverse("route", args=[self.tree.tree_id, node.id], fragment=anchor)

    def entry(self, node):
        return {
            "title": node.incoming_action or "Inizio del racconto",
            "url": self.node_url(node), "depth": node.depth, "status": node.status,
            "source": node.source, "selected": self.active.id == node.id and not self.original,
            "on_path": node.id in self.path_ids,
        }

    def choice(self, node):
        return {**self.entry(node), "preview": node.segment.strip()}

    def map(self):
        def branch(node):
            return {
                **self.entry(node),
                "children": [branch(self.paths.nodes[identifier]) for identifier in node.children],
            }
        return branch(self.paths.nodes[self.tree.root_id])

    def chapters(self):
        for index, node in enumerate(self.path):
            yield {
                "node": node, "text": node.segment.strip(),
                "choice_url": self.node_url(node, anchor="bivio") if node.children else "",
                "decision_number": index + 1,
            }

    def context(self):
        tree = self.tree
        meta = tree.seed.model_extra
        return {
            "tree": tree, "is_demo": tree.tree_id == DEMO_ID, "original": self.original,
            "title": tree.title, "genre": meta.get("genre"), "setting": meta.get("setting"),
            "synopsis": tree.provenance.model_extra.get("synopsis"),
            "original_url": self.original_url,
            "first_choice_url": self.node_url(
                self.paths.nodes[tree.root_id], anchor="bivio" if self.paths.nodes[tree.root_id].children else "lettura"
            ),
            "active": self.active, "choices": self.choices, "chapters": list(self.chapters()),
            "map_root": self.map(), "results": self.results,
            "parent_url": self.node_url(self.paths.nodes[self.active.parent_id]) if self.active.parent_id else "",
            "ending_count": sum(node.status == "terminal" for node in tree.nodes),
        }


class ReaderView(View):
    def get(self, request, tree_id, node_id=None):
        try:
            tree = StoryLibrary(settings.DATA_DIR).read(tree_id)
        except (OSError, ValueError) as error:
            raise Http404("Racconto non trovato") from error
        return render(request, "atlas/reader.html", Reader(tree, node_id).context())


def catalog_entries():
    stories = StoryLibrary(settings.DATA_DIR).stories()
    stories.sort(key=lambda tree: (tree.tree_id != DEMO_ID, tree.title.casefold()))
    return [
        {
            "id": tree.tree_id, "title": tree.title, "url": reverse("story", args=[tree.tree_id]),
            "genre": (tree.seed.model_extra.get("genre") or "").capitalize(), "height": tree.height_target,
            "synopsis": tree.provenance.model_extra.get("synopsis") or "",
            "endings": sum(node.status == "terminal" for node in tree.nodes),
            "select_url": reverse("home", query={"storia": tree.tree_id}, fragment="esplora"),
        }
        for tree in stories
    ]


class HomeView(View):
    def get(self, request):
        catalog = catalog_entries()
        identifier = request.GET.get("storia")
        selected = next((story for story in catalog if story["id"] == identifier), catalog[0] if catalog else None)
        return render(request, "atlas/home.html", {"catalog": catalog, "selected": selected})


class CatalogView(View):
    def get(self, request):
        return render(request, "atlas/catalog.html", {"catalog": catalog_entries()})


@method_decorator(never_cache, name="dispatch")
class StoryExportView(View):
    def get(self, request):
        return JsonResponse(
            story_bundle(settings.DATA_DIR),
            json_dumps_params={"ensure_ascii": False, "indent": 2},
            headers={"Content-Disposition": 'attachment; filename="atlantide-storie.json"'},
        )


@method_decorator(never_cache, name="dispatch")
class PreferencesView(View):
    def render(self, request, form, *, saved=False, status=200):
        return render(request, self.template_name, {
            "form": form, "saved": saved, **self.preference_context(form.preferences),
        }, status=status)

    def preference_context(self, preferences):
        return {}

    def get(self, request):
        preferences = PreferenceStore(settings.DATA_DIR).load()
        return self.render(request, self.form_class(preferences), saved=request.GET.get("salvate") == "1")

    def post(self, request):
        store = PreferenceStore(settings.DATA_DIR)
        try:
            with store.writer_lock():
                form = self.form_class(store.load(), request.POST)
                if not form.is_valid():
                    return self.render(request, form, status=400)
                store.save(form.result)
        except (OSError, LockException):
            form = self.form_class(store.load(), request.POST)
            form.is_valid()
            form.add_error(None, "Impossibile salvare le opzioni. Controlla la cartella dei dati.")
            return self.render(request, form, status=500)
        return redirect(reverse(self.url_name, query={"salvate": "1"}))


@method_decorator(sensitive_post_parameters("api_key"), name="dispatch")
class OptionsView(PreferencesView):
    form_class = OptionsForm
    template_name = "atlas/options.html"
    url_name = "options"

    def preference_context(self, preferences):
        return {
            "has_saved_key": bool(preferences.api_key),
            "has_environment_key": not preferences.api_key and bool(preferences.credential()),
        }


class SeedCatalogView(PreferencesView):
    form_class = SeedCatalogForm
    template_name = "atlas/seed_catalog.html"
    url_name = "seed-catalog"


@method_decorator(never_cache, name="dispatch")
class GenerateView(View):
    def render(self, request, form, config, *, status=200):
        with Workspace(settings.DATA_DIR) as workspace:
            recent = workspace.connection.execute(
                """SELECT run_id, COUNT(*) AS total, SUM(status='complete') AS published
                   FROM jobs WHERE run_id GLOB 'web_*' GROUP BY run_id ORDER BY MAX(updated_at) DESC LIMIT 5"""
            ).fetchall()
        return render(request, "atlas/generate.html", {
            "form": form, "config": config, "recent": recent,
        }, status=status)

    def get(self, request):
        config = PreferenceStore(settings.DATA_DIR).load().config
        return self.render(request, GenerationForm(label_suffix=""), config)

    def post(self, request):
        preferences = PreferenceStore(settings.DATA_DIR).load()
        config = preferences.config
        form = GenerationForm(request.POST, label_suffix="")
        if not form.is_valid():
            return self.render(request, form, config, status=400)
        backends = (config.llm, config.judge, config.embeddings)
        if any(backend and backend.provider == "openai" for backend in backends) and not preferences.credential():
            form.add_error(None, "Configura una chiave OpenAI in Opzioni prima di avviare la generazione.")
            return self.render(request, form, config, status=400)
        seed = form.cleaned_data["master_seed"]
        run_id = "web_" + token_hex(6)
        run = config.model_copy(update={
            "run_id": run_id, "master_seed": seed if seed is not None else randbelow(2**31),
            "generation": config.generation.model_copy(update={"count": form.cleaned_data["count"]}),
        })
        try:
            generator.launch(settings.DATA_DIR, run_id, config=run)
        except GenerationBusy as error:
            form.add_error(None, str(error))
            return self.render(request, form, config, status=409)
        return redirect("generation-run", run_id=run_id)


def generation_status(run_id):
    with Workspace(settings.DATA_DIR) as workspace:
        rows = workspace.jobs(run_id)
        if not rows:
            raise Http404("Generazione non trovata")
        seed = workspace.config(run_id).master_seed
    active = generator.active(settings.DATA_DIR, run_id)
    jobs = [{
        "number": row["job_index"] + 1, "label": JOB_LABELS.get(row["status"], "In elaborazione"),
        "error": row["error"], "url": reverse("story", args=[row["tree_id"]]) if row["tree_id"] else "",
    } for row in rows]
    finished = sum(row["status"] in FINAL_STATES for row in rows)
    return {
        "run_id": run_id, "seed": seed, "active": active, "jobs": jobs, "finished": finished,
        "total": len(rows), "can_resume": not active and finished < len(rows),
        "headline": "Generazione in corso" if active else "Generazione sospesa" if finished < len(rows)
        else "Generazione terminata",
    }


@method_decorator(never_cache, name="dispatch")
class GenerationRunView(View):
    def get(self, request, run_id):
        return render(request, "atlas/generation_run.html", generation_status(run_id))

    def post(self, request, run_id):
        status = generation_status(run_id)
        if status["can_resume"]:
            try:
                generator.launch(settings.DATA_DIR, run_id)
            except (GenerationBusy, ValueError) as error:
                return render(request, "atlas/generation_run.html", {**status, "error": str(error)}, status=409)
        return redirect("generation-run", run_id=run_id)


@method_decorator(never_cache, name="dispatch")
class GenerationStatusView(View):
    def get(self, request, run_id):
        return JsonResponse(generation_status(run_id))
