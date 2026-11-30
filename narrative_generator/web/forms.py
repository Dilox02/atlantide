from django import forms
from pydantic import SecretStr, ValidationError

from narrative_generator.config import (
    OPENAI_EMBEDDINGS,
    OPENAI_ENDPOINT,
    OPENAI_MODEL,
    Backend,
    Embedding,
    Generation,
)
from narrative_generator.preferences import Preferences
from narrative_generator.providers import api_token, local_endpoint
from narrative_generator.seeds import STORY_AXES, SeedCatalog

PROVIDERS = (
    ("openai_compatible", "Locale · LM Studio o compatibile OpenAI"),
    ("ollama", "Locale · Ollama"),
    ("openai", "OpenAI API"),
)
OLLAMA_DEFAULTS = {
    "local_endpoint": "http://127.0.0.1:11434",
    "local_model": "gemma3:4b",
    "local_embedding_model": "nomic-embed-text",
}

STORY_FIELDS = {
    "count": ("Numero di racconti", "Totale dei racconti nel run."),
    "height": ("Profondità", "Numero di bivi nella storia originale."),
    "branching_max": ("Rami per bivio", "Include la scelta originale."),
    "master_seed": ("Seed principale", ""),
}

ADVANCED_FIELDS = {
    "max_nodes": ("Nodi per albero", ""),
    "max_model_calls": ("Chiamate per albero", ""),
    "max_generated_tokens": ("Token per albero", ""),
    "max_retries": ("Tentativi di correzione", ""),
    "max_seed_attempts": ("Tentativi per seed", ""),
    "base_temperature": ("Temperatura originale", ""),
    "branch_temperature": ("Temperatura alternative", ""),
    "judge_temperature": ("Temperatura verifica", ""),
}


def generation_fields():
    fields = {}
    for name, (label, help_text) in (STORY_FIELDS | ADVANCED_FIELDS).items():
        if name == "master_seed":
            fields[name] = forms.IntegerField(label=label, help_text=help_text)
            continue
        model_field = Generation.model_fields[name]
        bounds = {
            arg: getattr(constraint, key)
            for constraint in model_field.metadata
            for key, arg in (("ge", "min_value"), ("le", "max_value"))
            if hasattr(constraint, key)
        }
        field_type = forms.FloatField if model_field.annotation is float else forms.IntegerField
        fields[name] = field_type(label=label, help_text=help_text, **bounds)
        if field_type is forms.FloatField:
            fields[name].widget.attrs["step"] = "0.01"
    return fields


class OptionsForm(forms.Form):
    provider = forms.ChoiceField(label="Provider", choices=PROVIDERS)
    local_endpoint = forms.CharField(label="Endpoint del modello", max_length=256, required=False)
    local_model = forms.CharField(label="Modello locale", max_length=180, required=False)
    local_embedding_model = forms.CharField(label="Modello per gli embedding", max_length=180, required=False)
    local_embedding_endpoint = forms.CharField(
        label="Endpoint degli embedding", max_length=256, required=False,
        help_text="Se vuoto, usa l’endpoint del modello.",
    )
    openai_model = forms.CharField(label="Modello OpenAI", max_length=180, required=False)
    openai_embedding_model = forms.CharField(label="Modello OpenAI per gli embedding", max_length=180, required=False)
    api_key = forms.CharField(
        label="Chiave API OpenAI", max_length=512, required=False,
        widget=forms.PasswordInput(attrs={"autocomplete": "new-password", "spellcheck": "false"}),
        help_text="Lascia vuoto per usare la chiave già salvata o OPENAI_API_KEY.",
    )
    remove_api_key = forms.BooleanField(label="Rimuovi la chiave salvata", required=False)
    max_output_tokens = forms.IntegerField(label="Token per risposta", min_value=64)
    timeout_seconds = forms.IntegerField(label="Timeout in secondi", min_value=1)
    structured_output = forms.BooleanField(label="Richiedi output JSON strutturato", required=False)

    def __init__(self, preferences: Preferences, *args, **kwargs):
        self.preferences = preferences
        config = preferences.config
        llm, embedding = config.llm, config.embeddings
        hosted = llm.provider == "openai"
        local_defaults = Backend()
        embedding_defaults = Embedding()
        initial = {
            **config.generation.model_dump(), "master_seed": config.master_seed, "provider": llm.provider,
            "local_endpoint": local_defaults.endpoint if hosted else llm.endpoint,
            "local_model": local_defaults.model if hosted else llm.model,
            "local_embedding_model": embedding_defaults.model if hosted else embedding.model,
            "local_embedding_endpoint": "" if hosted or embedding.endpoint == llm.endpoint else embedding.endpoint,
            "openai_model": llm.model if hosted else OPENAI_MODEL,
            "openai_embedding_model": embedding.model if hosted else OPENAI_EMBEDDINGS,
            "max_output_tokens": llm.max_output_tokens, "timeout_seconds": llm.timeout_seconds,
            "structured_output": llm.structured_output,
        }
        super().__init__(*args, initial=initial, label_suffix="", **kwargs)
        self.fields.update(generation_fields())
        compatible = {
            "local_endpoint": local_defaults.endpoint, "local_model": local_defaults.model,
            "local_embedding_model": embedding_defaults.model,
        }
        for field, value in OLLAMA_DEFAULTS.items():
            self.fields[field].widget.attrs.update({"data-ollama": value, "data-compatible": compatible[field]})

    @property
    def story_fields(self):
        return [self[name] for name in STORY_FIELDS]

    @property
    def advanced_fields(self):
        return [self[name] for name in ADVANCED_FIELDS]

    @property
    def local_fields(self):
        return [self[name] for name in ("local_endpoint", "local_model", "local_embedding_model", "local_embedding_endpoint")]

    @property
    def openai_fields(self):
        return [self[name] for name in ("openai_model", "openai_embedding_model", "api_key")]

    def clean(self):
        values = super().clean()
        if self.errors:
            return values
        provider = values["provider"]
        key = self.preferences.api_key
        if provider == "openai":
            endpoint = embedding_endpoint = OPENAI_ENDPOINT
            model = values["openai_model"] or OPENAI_MODEL
            embedding_model = values["openai_embedding_model"] or OPENAI_EMBEDDINGS
            if values["remove_api_key"]:
                key = None
            elif values["api_key"]:
                try:
                    key = SecretStr(api_token(values["api_key"]))
                except ValueError as error:
                    self.add_error("api_key", str(error))
        else:
            endpoint = self.clean_endpoint("local_endpoint")
            embedding_endpoint = self.clean_endpoint("local_embedding_endpoint") if values["local_embedding_endpoint"] else endpoint
            model = values["local_model"]
            embedding_model = values["local_embedding_model"]
            for field in ("local_model", "local_embedding_model"):
                if not values[field]:
                    self.add_error(field, "Inserisci il nome del modello.")
        if values["max_nodes"] <= values["height"]:
            self.add_error("max_nodes", "Servono almeno tanti nodi quanti sono i bivi, più la radice.")
        if self.errors:
            return values

        config = self.preferences.config
        generation = {name: values[name] for name in Generation.model_fields}
        backend = {"provider": provider, "endpoint": endpoint, "model": model,
                   "max_output_tokens": values["max_output_tokens"], "timeout_seconds": values["timeout_seconds"],
                   "structured_output": values["structured_output"]}
        if (provider, model) == (config.llm.provider, config.llm.model):
            backend["reasoning_effort"] = config.llm.reasoning_effort
        embedding = {**config.embeddings.model_dump(), "provider": provider, "endpoint": embedding_endpoint,
                     "model": embedding_model, "timeout_seconds": values["timeout_seconds"]}
        if embedding_model != config.embeddings.model or provider != config.embeddings.provider:
            is_nomic = embedding_model == "text-embedding-nomic-embed-text-v1.5"
            embedding["document_prefix"] = "search_document: " if is_nomic and provider == "openai_compatible" else ""
        try:
            updated = config.model_copy(update={
                "master_seed": values["master_seed"], "generation": Generation.model_validate(generation),
                "llm": Backend.model_validate(backend), "embeddings": Embedding.model_validate(embedding),
            })
            self.result = Preferences(config=updated, api_key=key)
        except ValidationError:
            self.add_error(None, "Controlla i valori della configurazione.")
        return values

    def clean_endpoint(self, field):
        try:
            return local_endpoint(self.cleaned_data[field])
        except ValueError as error:
            self.add_error(field, str(error))
            return ""


class SeedCatalogForm(forms.Form):
    def __init__(self, preferences: Preferences, *args, **kwargs):
        self.preferences = preferences
        initial = {
            name: "\n".join(map(str, entries))
            for name, entries in preferences.config.seed_catalog.model_dump().items()
        }
        super().__init__(*args, initial=initial, label_suffix="", **kwargs)
        for name, field in SeedCatalog.model_fields.items():
            self.fields[name] = forms.CharField(
                label=field.title, help_text=field.description or "",
                max_length=12_100, widget=forms.Textarea(attrs={"rows": 6}),
                error_messages={"required": "Inserisci almeno una voce."},
            )

    @property
    def story_fields(self):
        return [self[name] for name in (*STORY_AXES, "mechanisms")]

    @property
    def character_fields(self):
        return [self[name] for name in ("names", "traits", "character_counts")]

    def clean(self):
        values = super().clean()
        if self.errors:
            return values
        entries = {name: [line.strip() for line in text.splitlines() if line.strip()] for name, text in values.items()}
        try:
            catalog = SeedCatalog.model_validate(entries)
        except ValidationError as error:
            for problem in error.errors(include_input=False, include_url=False):
                name = problem["loc"][0]
                custom = problem.get("ctx", {}).get("error")
                if custom:
                    message = str(custom)
                elif name == "character_counts":
                    message = "Inserisci solo i numeri 1, 2 o 3, uno per riga."
                else:
                    message = "Usa da 1 a 100 voci, ognuna di massimo 120 caratteri."
                self.add_error(name, message)
            return values
        config = self.preferences.config.model_copy(update={"seed_catalog": catalog})
        self.result = self.preferences.model_copy(update={"config": config})
        return values


class GenerationForm(forms.Form):
    count = forms.IntegerField(label="Numero di racconti", min_value=1, initial=1)
    master_seed = forms.IntegerField(label="Seed", required=False, help_text="Lascia vuoto per estrarne uno nuovo.")
