"""Configuration centralisée (variables d'environnement / fichier .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv est optionnel
    pass

ROOT = Path(__file__).resolve().parent.parent

# Fournisseurs LLM supportés. Tous exposent une API compatible OpenAI,
# ce qui permet d'utiliser un seul client.
PROVIDERS = {
    "none": {"label": "Aucun (mode hors ligne, règles)", "base_url": None, "key_env": None,
             "default_model": ""},
    "gemini": {"label": "Google Gemini (AI Studio)",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "default_model": "gemini-flash-latest"},
    "groq": {"label": "Groq (modèles open source)", "base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "default_model": "openai/gpt-oss-120b"},
    "ollama": {"label": "Ollama (local)", "base_url": None, "key_env": None,
               "default_model": "qwen3:8b"},
}


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass
class LLMSettings:
    provider: str = "none"
    model: str = ""
    api_key: str = ""
    base_url: str | None = None
    temperature: float = 0.1

    @classmethod
    def from_env(cls, prefix: str = "LLM") -> "LLMSettings":
        provider = _env(f"{prefix}_PROVIDER").lower()
        model = _env(f"{prefix}_MODEL")
        if not provider and prefix != "LLM":
            # Par défaut, le critique utilise le même LLM que les autres agents.
            provider, model = _env("LLM_PROVIDER").lower(), _env("LLM_MODEL")
        provider = provider or "none"
        if provider not in PROVIDERS:
            raise ValueError(f"Fournisseur LLM inconnu : {provider}")
        return cls.build(provider, model)

    @classmethod
    def build(cls, provider: str, model: str = "", api_key: str = "") -> "LLMSettings":
        spec = PROVIDERS[provider]
        base_url = spec["base_url"]
        if provider == "ollama":
            # API native d'Ollama (permet de régler num_ctx, ignoré par l'endpoint /v1)
            base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        elif spec["key_env"]:
            api_key = api_key or _env(spec["key_env"])
        return cls(provider=provider, model=model or spec["default_model"], api_key=api_key,
                   base_url=base_url)


@dataclass
class PipelineConfig:
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", str(ROOT / "data" / "raw")))
    level: str = "category"           # niveau de prévision : "category" ou "store"
    horizon: int = 0                  # 0 = automatique (14 jours ou 4 semaines)
    max_history_days: int = 730       # historique conservé pour accélérer les calculs
    docs_dir: str = str(ROOT / "business_docs")
    output_dir: str = str(ROOT / "outputs")
    max_critic_rounds: int = 2
    llm: LLMSettings = field(default_factory=lambda: LLMSettings.from_env("LLM"))
    critic_llm: LLMSettings = field(default_factory=lambda: LLMSettings.from_env("CRITIC"))
