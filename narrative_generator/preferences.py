import os
from pathlib import Path

import portalocker
from pydantic import BaseModel, SecretStr, ValidationError

from .config import DEFAULT_CONFIG, Config, load_config
from .domain import canonical, digest
from .seeds import DEFAULT_CATALOG
from .storage import write_json


class Preferences(BaseModel):
    config: Config
    api_key: SecretStr | None = None

    def credential(self) -> str | None:
        if self.api_key:
            return self.api_key.get_secret_value()
        return os.getenv("OPENAI_API_KEY", "").strip() or None


class PreferenceStore:
    def __init__(self, directory: Path):
        self.path = directory / "options.json"

    def load(self) -> Preferences:
        try:
            return Preferences.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return Preferences(config=load_config(DEFAULT_CONFIG))
        except ValidationError:
            raise ValueError("Il file delle opzioni di Atlantide contiene valori non validi.") from None

    def writer_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return portalocker.Lock(self.path.with_suffix(".lock"), mode="a", timeout=2)

    def save(self, preferences: Preferences) -> None:
        contents = preferences.config.model_dump(mode="json", exclude={"run_id"})
        fingerprint = contents.copy()
        if preferences.config.seed_catalog == DEFAULT_CATALOG:
            del fingerprint["seed_catalog"]
        run_id = "atlantide_" + digest(canonical(fingerprint))[:12]
        write_json(self.path, {
            "config": {**contents, "run_id": run_id},
            "api_key": preferences.api_key.get_secret_value() if preferences.api_key else None,
        })
