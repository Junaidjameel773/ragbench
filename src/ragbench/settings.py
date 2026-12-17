"""Settings from environment variables, with an optional `.env` file as fallback."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    target_url: str = "http://localhost:8000"
    api_key: str = ""
    collection: str = "eval"
    k: int = 5
    judge_base_url: str = "https://api.openai.com/v1"
    judge_model: str = "gpt-4o-mini"
    judge_api_key: str = ""


def read_dotenv(path: str | Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines. Blank lines and # comments are skipped."""
    path = Path(path)
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_settings(env: Mapping[str, str] = os.environ, dotenv: str | Path = ".env") -> Settings:
    """Build Settings from `env`, falling back to `dotenv`, then defaults. Empty means unset."""
    values = {**read_dotenv(dotenv), **env}
    default = Settings()

    def get(name: str, fallback: str) -> str:
        return values.get(f"RAGBENCH_{name}") or fallback

    raw_k = get("K", str(default.k))
    try:
        k = int(raw_k)
    except ValueError:
        k = 0
    if k < 1:
        raise ValueError(f"RAGBENCH_K must be an integer >= 1, got {raw_k!r}")

    return Settings(
        target_url=get("TARGET_URL", default.target_url).rstrip("/"),
        api_key=get("API_KEY", default.api_key),
        collection=get("COLLECTION", default.collection),
        k=k,
        judge_base_url=get("JUDGE_BASE_URL", default.judge_base_url),
        judge_model=get("JUDGE_MODEL", default.judge_model),
        judge_api_key=get("JUDGE_API_KEY", default.judge_api_key),
    )
