"""Client LLM unifié.

* Gemini et Groq : API compatible OpenAI (SDK ``openai``).
* Ollama : API native (/api/chat) pour pouvoir fixer ``num_ctx``.
* « none » : aucun appel ; les agents utilisent alors leur logique à base de règles.

Le LLM ne calcule jamais de chiffres : il reçoit les faits calculés par Pandas /
scikit-learn et doit les citer par identifiant.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request

from .config import LLMSettings


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    """Extrait le premier objet JSON d'une réponse (tolère balises <think> et blocs ```json)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise LLMError("Aucun JSON dans la réponse du LLM")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text[start:])
    return obj


class LLMClient:
    def __init__(self, settings: LLMSettings):
        self.s = settings
        self.calls = 0
        self._client = None

    @property
    def enabled(self) -> bool:
        if self.s.provider == "none":
            return False
        if self.s.provider in ("gemini", "groq") and not self.s.api_key:
            return False
        return True

    @property
    def name(self) -> str:
        return "règles (sans LLM)" if not self.enabled else f"{self.s.provider}:{self.s.model}"

    # ------------------------------------------------------------------
    def complete(self, system: str, user: str, json_mode: bool = True) -> str:
        if not self.enabled:
            raise LLMError("LLM désactivé")
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                self.calls += 1
                if self.s.provider == "ollama":
                    return self._ollama(system, user, json_mode)
                return self._openai_compatible(system, user, json_mode)
            except Exception as exc:  # quota, réseau, JSON mode non supporté...
                last_exc = exc
                msg = str(exc).lower()
                if "response_format" in msg or ("json" in msg and "support" in msg):
                    json_mode = False
                busy = any(k in msg for k in ("429", "rate", "503", "unavailable", "overloaded", "high demand"))
                if attempt < 2:
                    time.sleep(3 * (attempt + 1) if busy else 0.5)
        raise LLMError(f"Échec de l'appel LLM ({self.name}) : {last_exc}")

    def complete_json(self, system: str, user: str):
        raw = self.complete(system, user, json_mode=True)
        try:
            return extract_json(raw)
        except (LLMError, json.JSONDecodeError):
            fix = self.complete(system, user + "\n\nRéponds UNIQUEMENT avec un JSON valide, sans texte autour.",
                                json_mode=True)
            return extract_json(fix)

    # ------------------------------------------------------------------
    def _openai_compatible(self, system: str, user: str, json_mode: bool) -> str:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.s.api_key, base_url=self.s.base_url, timeout=180, max_retries=1)
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._client.chat.completions.create(
            model=self.s.model, temperature=self.s.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs)
        return resp.choices[0].message.content or ""

    def _ollama(self, system: str, user: str, json_mode: bool) -> str:
        payload = {
            "model": self.s.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.s.temperature,
                        "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384"))},
        }
        if json_mode:
            payload["format"] = "json"
        req = urllib.request.Request(f"{self.s.base_url}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())["message"]["content"]


class LLMChain:
    """Essaie plusieurs LLM dans l'ordre (ex. Gemini puis Groq) avant d'abandonner.

    Même interface que LLMClient ; `name` indique le modèle qui a effectivement répondu.
    """

    def __init__(self, clients: list[LLMClient]):
        seen, self.clients = set(), []
        for c in clients:
            key = (c.s.provider, c.s.model)
            if c.enabled and key not in seen:
                seen.add(key)
                self.clients.append(c)
        self.used: LLMClient | None = None
        self.errors: list[str] = []

    @property
    def enabled(self) -> bool:
        return bool(self.clients)

    @property
    def name(self) -> str:
        if self.used is not None:
            return self.used.name
        return " → ".join(c.name for c in self.clients) or "règles (sans LLM)"

    def _run(self, method: str, *args):
        self.errors = []
        for c in self.clients:
            try:
                out = getattr(c, method)(*args)
                self.used = c
                return out
            except Exception as exc:
                self.errors.append(f"{c.name} : {exc}")
        raise LLMError(" | ".join(self.errors) or "aucun LLM configuré")

    def complete(self, system: str, user: str, json_mode: bool = True) -> str:
        return self._run("complete", system, user, json_mode)

    def complete_json(self, system: str, user: str):
        return self._run("complete_json", system, user)


def agent_llm(cfg) -> LLMChain:
    """LLM des agents : le LLM principal, puis celui du critique en secours."""
    return LLMChain([LLMClient(cfg.llm), LLMClient(cfg.critic_llm)])
