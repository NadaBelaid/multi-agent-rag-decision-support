"""Tests de bout en bout (sans réseau : les LLM sont simulés par un serveur HTTP local).

Les données de test sont générées par tests/synthetic_data.py (vérité terrain connue) ;
la plateforme, elle, n'utilise que les données Kaggle réelles.

    pytest -q
"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from decision_system.agents.analysis import run_analysis
from decision_system.agents.critic import Critic
from decision_system.agents.prediction import run_prediction
from decision_system.agents.recommendation import Recommendation
from decision_system.config import LLMSettings, PipelineConfig
from decision_system.data.loader import load_dataset
from decision_system.graph import run_pipeline
from decision_system.llm import LLMClient
from decision_system.rag.retriever import Retriever, retrieve_context


# ---------------------------------------------------------------------------
# LLM simulé : comportement déterministe qui exerce la boucle critique
# ---------------------------------------------------------------------------
def fake_llm_answer(system: str, user: str):
    if "assistant décisionnel" in system:
        if "inventé" in user:
            return "Les ventes ont bondi de 99,9 % [TAB-999]."
        line = re.search(r"\[((?:KPI|TAB)-\d{3})\] Croissance des ventes[^\n]*Magasin 7[^\n]*= ([+\-]\d+,\d) %", user)
        return f"Les ventes du Magasin 7 évoluent de {line.group(2)} % sur 90 jours [{line.group(1)}]."
    if "agent critique" in system:
        ids = re.findall(r'"id": "(REC-\d+)"', user)
        return {"evaluations": [{"id": i, "verdict": "valide", "problemes": [], "confiance": 0.9} for i in ids]}
    if "synthèse exécutive" in system:
        first = re.search(r"évoluent de ([+\-]\d+,\d) %", user)
        return {"synthese": f"Les ventes évoluent de {first.group(1)} % sur 28 jours." if first else "RAS."}
    fact = re.search(r"\[(KPI-\d+)\] Croissance des ventes CLEANING \(90[^=]*= ([+\-]\d+,\d) %", user)
    doc = re.search(r"\[(DOC-plan_strategique-\d+)\]", user).group(1)
    good = {"titre": "Revue de catégorie CLEANING", "action": "Lancer une revue de catégorie.",
            "justification": f"Les ventes évoluent de {fact.group(2)} % sur 90 jours.",
            "preuves": [fact.group(1), doc], "impact_attendu": "Enrayer le déclin.", "priorite": "haute",
            "responsable": "Direction commerciale", "horizon": "30 jours"}
    if "problemes_signales" in user:  # tour de révision : on corrige le chiffre
        return {"recommandations": [dict(good, id="REC-02", titre="Promotion pilote CLEANING")]}
    wrong = dict(good, titre="Promotion pilote CLEANING", justification="Les ventes chutent de 42,0 %.")
    return {"recommandations": [good, wrong]}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        ans = fake_llm_answer(msgs[0]["content"], msgs[1]["content"])
        content = ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)
        if self.path.endswith("/api/chat"):
            out = {"message": {"role": "assistant", "content": content}, "done": True}
        else:
            out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content}}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Données de test au format Favorita (générées, avec des situations connues à retrouver)."""
    from tests.synthetic_data import generate

    return str(generate(tmp_path_factory.mktemp("data") / "raw"))


@pytest.fixture(scope="module")
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


# ---------------------------------------------------------------------------
def test_offline_pipeline(tmp_path, data_dir):
    cfg = PipelineConfig(data_dir=data_dir, output_dir=str(tmp_path), llm=LLMSettings.build("none"),
                         critic_llm=LLMSettings.build("none"))
    state = run_pipeline(cfg)
    recs = state["recommendations"]
    assert len(recs) >= 5
    known = {f.id for f in state["analysis"].facts + state["prediction"].facts} | \
            {c.id for c in state["retriever"].chunks}
    for r in recs:
        assert r.status == "valide", (r.id, r.critic_notes)
        assert set(r.evidence) <= known
    titles = " ".join(r.title for r in recs)
    assert "Magasin 7" in titles and "CLEANING" in titles and "DAIRY" in titles  # histoires injectées
    for path in state["report"]["files"].values():
        assert (tmp_path / path.split("/")[-1]).exists()
    assert state["prediction"].metrics["wape_modele_pct"] < state["prediction"].metrics["wape_reference_pct"]


def test_critic_catches_errors(data_dir):
    ds = load_dataset(data_dir)
    facts = run_analysis(ds).facts + run_prediction(ds).facts
    retriever = Retriever(PipelineConfig().docs_dir)
    docs, _ = retrieve_context(retriever, facts)
    critic = Critic(facts, docs, retriever, LLMClient(LLMSettings.build("none")))
    bad = [
        Recommendation("REC-90", "Remise", "Appliquer une remise de 40 % sur DAIRY.", "",
                       [facts[0].id, "DOC-politique_promotions-2"]),
        Recommendation("REC-91", "Fantôme", "Faire X.", "", ["KPI-999"]),
        Recommendation("REC-92", "Chiffre inventé", "Faire Y.", "Les ventes ont bondi de 77,7 %.",
                       [facts[2].id, "DOC-plan_strategique-1"]),
    ]
    res = critic.review(bad, 1)
    status = {v["id"]: v["verdict"] for v in res.verdicts}
    assert status == {"REC-90": "rejete", "REC-91": "rejete", "REC-92": "a_reviser"}
    assert res.policies["remise_max_pct"] == 30


@pytest.mark.parametrize("provider", ["groq", "ollama"])
def test_llm_revision_loop(tmp_path, fake_server, provider, data_dir):
    base = f"{fake_server}/v1" if provider == "groq" else fake_server
    llm = LLMSettings(provider=provider, model="fake", api_key="test", base_url=base)
    cfg = PipelineConfig(data_dir=data_dir, output_dir=str(tmp_path), llm=llm, critic_llm=llm)
    state = run_pipeline(cfg)
    history = state["critic_history"]
    assert len(history) == 2 and history[0]["a_reviser"] == 1      # le critique a renvoyé une recommandation
    assert all(r.status == "valide" for r in state["recommendations"])
    assert any(r.revisions == 1 for r in state["recommendations"])
    assert "chiffres vérifiés" in state["report"]["markdown"]


def test_walmart_format(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-02-05", "2012-10-26", freq="W-FRI")
    rows = [(s, d, x.strftime("%Y-%m-%d"), max(0, rng.normal(20000, 3000)), x.month == 11)
            for s in (1, 2) for d in (1, 2) for x in dates]
    pd.DataFrame(rows, columns=["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"]).to_csv(
        tmp_path / "train.csv", index=False)
    ds = load_dataset(tmp_path)
    assert ds.source == "walmart" and ds.freq == "W"
    assert run_analysis(ds).facts
    pr = run_prediction(ds)
    assert pr.horizon == 4 and len(pr.forecast) == 4 * ds.sales["category"].nunique()


def test_assistant_chat(tmp_path, fake_server, data_dir):
    from decision_system.assistant import Assistant, load_history, save_history
    from decision_system.llm import agent_llm

    llm = LLMSettings(provider="groq", model="fake", api_key="test", base_url=f"{fake_server}/v1")
    cfg = PipelineConfig(data_dir=data_dir, output_dir=str(tmp_path), llm=llm, critic_llm=llm)
    state = run_pipeline(cfg)
    assistant = Assistant(state, agent_llm(cfg))
    res = assistant.answer("Quelle est la croissance des ventes du Magasin 7 ?")
    assert res["mode"] == "groq:fake" and res["verifie"], res
    assert "Magasin 7" in res["content"] and re.search(r"\[(KPI|TAB)-\d{3}\]", res["content"])
    bad = assistant.answer("Donne un chiffre inventé")              # le faux LLM invente 99,9 % et TAB-999
    assert not bad["verifie"] and len(bad["problemes"]) == 2
    offline = Assistant(state, agent_llm(PipelineConfig(data_dir=data_dir, llm=LLMSettings.build("none"),
                                                        critic_llm=LLMSettings.build("none"))))
    assert offline.answer("ventes du magasin 7")["mode"] == "recherche sans LLM"
    save_history(tmp_path / "h.json", [{"role": "user", "content": "x", "time": "01/01/2026 10:00:00"}])
    assert load_history(tmp_path / "h.json")[0]["time"] == "01/01/2026 10:00:00"
