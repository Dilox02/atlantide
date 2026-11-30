import json
import re
from dataclasses import asdict, dataclass
from ipaddress import ip_address
from math import hypot, isfinite
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .config import OPENAI_ENDPOINT, Backend, Embedding
from .domain import canonical


class BackendError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_endpoint(endpoint: str) -> str:
    error = "Inserisci un endpoint HTTP(S) locale, ad esempio http://127.0.0.1:1234/v1"
    try:
        address = urlsplit(endpoint)
        port = address.port
        try:
            local = ip_address(address.hostname).is_loopback
        except ValueError:
            local = address.hostname == "localhost"
    except ValueError as exc:
        raise ValueError(error) from exc
    if (not local or address.scheme not in {"http", "https"} or address.username is not None
            or address.password is not None or address.query or address.fragment or port == 0):
        raise ValueError(error)
    return endpoint.rstrip("/")


def api_token(value: str) -> str:
    if not re.fullmatch(r"[\x21-\x7e]{1,512}", value):
        raise ValueError("Inserisci una chiave API valida, senza spazi")
    return value


def hosted_schema(schema):
    if isinstance(schema, dict):
        return {key: hosted_schema(value) for key, value in schema.items() if key != "minLength"}
    if isinstance(schema, list):
        return [hosted_schema(item) for item in schema]
    return schema


class Endpoint:
    def __init__(self, config: Backend, *, api_key: str | None = None):
        self.config = config
        self.hosted = config.provider == "openai"
        self.headers = {"Content-Type": "application/json"}
        if self.hosted:
            if config.endpoint.rstrip("/") != OPENAI_ENDPOINT:
                raise ValueError("Usa l'endpoint ufficiale di OpenAI per questa modalità")
            if not api_key:
                raise ValueError("Configura una chiave OpenAI in Opzioni o in OPENAI_API_KEY")
            self.url = OPENAI_ENDPOINT
            self.headers["Authorization"] = f"Bearer {api_token(api_key)}"
        else:
            self.url = local_endpoint(config.endpoint)
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def post(self, path: str, payload: dict) -> dict:
        request = Request(
            self.url + path, data=canonical(payload).encode(), headers=self.headers
        )
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                return json.load(response)
        except HTTPError as error:
            detail = "" if self.hosted else " " + error.read(512).decode(errors="replace")
            raise BackendError(f"{self.config.model}: HTTP {error.code}{detail}") from error
        except (URLError, OSError, ValueError) as error:
            raise BackendError(f"{self.config.model}: {error}") from error


@dataclass
class ModelReply:
    content: str
    tokens: int
    prompt_tokens: int
    identifier: str | None
    finish_reason: str | None
    model_revision: str | None = None

    def data(self) -> dict:
        return asdict(self)


class LocalLLM(Protocol):
    config: Backend

    def generate_json(self, *, system: str, prompt: str, schema: dict,
                      seed: int, temperature: float, max_tokens: int) -> ModelReply: ...


class Embedder(Protocol):
    model_id: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class HTTPModel(Endpoint):
    def generate_json(self, *, system: str, prompt: str, schema: dict,
                      seed: int, temperature: float, max_tokens: int) -> ModelReply:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        sampling = {"seed": seed, "temperature": temperature, "top_p": .9}
        payload = {"model": self.config.model, "messages": messages, "stream": False}
        try:
            if self.config.provider == "ollama":
                payload.update(options={**sampling, "num_predict": max_tokens}, think=False)
                if self.config.structured_output:
                    payload["format"] = schema
                data = self.post("/api/chat", payload)
                return ModelReply(data["message"]["content"], data.get("eval_count", max_tokens),
                                  data.get("prompt_eval_count", 0), data.get("created_at"),
                                  data.get("done_reason"), data.get("model"))
            if self.hosted:
                payload.update(sampling, max_completion_tokens=max_tokens, store=False)
            else:
                payload.update(sampling, max_tokens=max_tokens, chat_template_kwargs={"enable_thinking": False})
            if self.config.reasoning_effort:
                payload["reasoning_effort"] = self.config.reasoning_effort
            if self.config.structured_output:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "story_result", "strict": True,
                        "schema": hosted_schema(schema) if self.hosted else schema,
                    },
                }
            data = self.post("/chat/completions", payload)
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return ModelReply(choice["message"]["content"] or "", usage.get("completion_tokens", max_tokens),
                              usage.get("prompt_tokens", 0), data.get("id"), choice.get("finish_reason"),
                              data.get("system_fingerprint") or data.get("model"))
        except (IndexError, KeyError, TypeError) as error:
            raise BackendError(f"Risposta inattesa da {self.config.model}") from error


class HTTPEmbedder(Endpoint):
    def __init__(self, config: Embedding, *, api_key: str | None = None):
        super().__init__(config, api_key=api_key)
        self.model_id = canonical([config.provider, config.model, config.document_prefix])

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self.config.model
        inputs = [self.config.document_prefix + text for text in texts]
        try:
            if self.config.provider == "ollama":
                vectors = self.post("/api/embed", {"model": model, "input": inputs})["embeddings"]
            else:
                data = self.post("/embeddings", {"model": model, "input": inputs})["data"]
                ordered = {item["index"]: item["embedding"] for item in data}
                vectors = [ordered[index] for index in range(len(inputs))]
            if len(vectors) != len(inputs) or len({len(vector) for vector in vectors}) != 1:
                raise ValueError("Dimensione o quantità di embedding non valida")
            normalized = []
            for vector in vectors:
                length = hypot(*vector)
                if not isfinite(length) or length == 0:
                    raise ValueError("Embedding non valido")
                normalized.append([component / length for component in vector])
            return normalized
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise BackendError(f"Embedding non valido da {model}") from error
