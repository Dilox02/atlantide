from random import Random
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .domain import canonical, digest, normalize

CATALOG_VERSION = "v1"
STORY_AXES = ("theme", "setting", "genre", "era", "goal_archetype", "obstacle", "style")
CHARACTER_ROLES = ("protagonista", "alleato", "testimone")

CatalogText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r"^[^\r\n]+$")]
CatalogList = Annotated[list[CatalogText], Field(min_length=1, max_length=100)]
CharacterCount = Annotated[int, Field(ge=1, le=len(CHARACTER_ROLES))]


class SeedCatalog(BaseModel):
    model_config = ConfigDict(validate_default=True)

    theme: CatalogList = Field(
        title="Temi", default_factory=lambda: ["collaborazione", "scoperta", "riparazione", "amicizia", "memoria", "viaggio"],
    )
    setting: CatalogList = Field(
        title="Ambientazioni", default_factory=lambda: [
            "faro", "biblioteca", "stazione di montagna", "orchidea orbitale",
            "laboratorio di liuteria", "villaggio lagunare",
        ],
    )
    genre: CatalogList = Field(
        title="Generi", default_factory=lambda: ["avventura", "realistico", "mistero", "fantascienza", "fantastico"],
    )
    era: CatalogList = Field(
        title="Epoche", default_factory=lambda: ["contemporanea", "passato immaginario", "futuro vicino"],
    )
    goal_archetype: CatalogList = Field(
        title="Obiettivi", default_factory=lambda: [
            "consegnare un oggetto", "coordinare il gruppo", "salvare un archivio",
            "mantenere una promessa", "scoprire una regola", "evitare una perdita",
        ],
    )
    obstacle: CatalogList = Field(
        title="Ostacoli", default_factory=lambda: [
            "risorsa limitata", "scadenza", "informazione mancante",
            "permesso negato", "strumento guasto", "vincoli in conflitto",
        ],
    )
    style: CatalogList = Field(
        title="Stili", default_factory=lambda: ["terza persona", "prima persona", "prosa semplice", "dialogo essenziale"],
    )
    mechanisms: CatalogList = Field(
        title="Meccanismi", default_factory=lambda: [
            "possesso", "tempo", "quantità", "permessi", "sequenza", "informazione osservabile",
        ],
    )
    names: CatalogList = Field(
        title="Nomi", default_factory=lambda: ["Nora", "Lia", "Elia", "Ada", "Mira", "Teo", "Lea", "Dario", "Samir", "Irene", "Eva"],
    )
    traits: CatalogList = Field(title="Tratti", default_factory=lambda: ["prudente", "curioso", "tenace"])
    character_counts: list[CharacterCount] = Field(
        title="Numero di personaggi", default_factory=lambda: [1, 2, 3], min_length=1, max_length=3,
        description="Inserisci i numeri ammessi da 1 a 3. Servono abbastanza nomi diversi.",
    )

    @field_validator("*")
    @classmethod
    def unique_entries(cls, entries):
        normalized = [normalize(item) if isinstance(item, str) else item for item in entries]
        if len(normalized) != len(set(normalized)):
            raise ValueError("Rimuovi le voci duplicate.")
        return entries

    @field_validator("character_counts")
    @classmethod
    def enough_names(cls, counts, info):
        if "names" in info.data and max(counts) > len(info.data["names"]):
            raise ValueError("Aggiungi abbastanza nomi diversi per il numero massimo di personaggi.")
        return counts

    @property
    def version(self) -> str:
        if self == DEFAULT_CATALOG:
            return CATALOG_VERSION
        return f"{CATALOG_VERSION}-{digest(canonical(self.model_dump()))[:12]}"


DEFAULT_CATALOG = SeedCatalog()


def integer_seed(*parts) -> int:
    return int(digest(canonical(parts))[:8], 16) % (2**31 - 1)


def sample_seed(master_seed: int, index: int, attempt: int, height: int, catalog: SeedCatalog | None = None) -> dict:
    catalog = catalog if catalog is not None else DEFAULT_CATALOG
    version = catalog.version
    number = integer_seed(master_seed, index, version, attempt)
    rng = Random(number)
    thematic_slots = [(theme, setting) for theme in catalog.theme for setting in catalog.setting]
    Random(integer_seed(master_seed, version, "strata")).shuffle(thematic_slots)
    theme, setting = thematic_slots[(index + attempt) % len(thematic_slots)]
    axes = {key: rng.choice(getattr(catalog, key)) for key in STORY_AXES}
    names = rng.sample(catalog.names, rng.choice(catalog.character_counts))
    characters = [
        {"id": f"c{i}", "name": name, "role": role, "trait": rng.choice(catalog.traits)}
        for i, (name, role) in enumerate(zip(names, CHARACTER_ROLES), 1)
    ]
    structural = {
        **axes, "theme": theme, "setting": setting,
        "mechanisms": rng.sample(catalog.mechanisms, min(2, len(catalog.mechanisms))),
        "character_roles": [person["role"] for person in characters], "difficulty": {"height": height},
    }
    return {
        **structural, "characters": characters, "rng_seed": number, "language": "it",
        "catalog_version": version, "seed_signature": digest(canonical(structural)),
    }
