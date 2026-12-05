"""Orchestration multi-agents avec LangGraph.

    START → chargement ─┬─> agent d'analyse ───┐
                        └─> agent de prédiction ┴─> RAG → recommandation → critique ─┐
                                                          ^                          │
                                                          └──── révision (≤ N) ──────┤
                                                                                     └─> rapport → END

Les agents d'analyse et de prédiction s'exécutent en parallèle ; le RAG attend
les deux. Si le critique demande des révisions, le graphe reboucle vers l'agent
de recommandation (nombre de tours borné).
"""
from __future__ import annotations

import operator
from pathlib import Path
import time
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents.analysis import AnalysisResult, run_analysis
from .agents.critic import Critic, CriticResult
from .agents.prediction import PredictionResult, run_prediction
from .agents.recommendation import Recommendation, generate_recommendations
from .config import PipelineConfig
from .data.loader import Dataset, load_dataset
from .facts import Fact
from .llm import LLMClient, agent_llm
from .rag.retriever import Retriever, retrieve_context
from .report import build_report


class State(TypedDict, total=False):
    config: PipelineConfig
    dataset: Dataset
    analysis: AnalysisResult
    prediction: PredictionResult
    retriever: Retriever
    documents: list[Fact]
    rag_log: list[dict]
    recommendations: list[Recommendation]
    rejected: list[Recommendation]
    critique: CriticResult
    critic_history: list[dict]
    critic_round: int
    report: dict
    trace: Annotated[list[dict], operator.add]


def _timed(agent: str, fn: Callable[[State], tuple[dict, str]]) -> Callable[[State], dict]:
    def node(state: State) -> dict:
        t0 = time.perf_counter()
        update, summary = fn(state)
        update["trace"] = [{"agent": agent, "duree_s": round(time.perf_counter() - t0, 2),
                            "resume": summary, "horodatage": time.strftime("%H:%M:%S")}]
        return update
    node.__name__ = agent
    return node


def _llms(cfg: PipelineConfig):
    """(LLM des agents avec secours, LLM du critique)."""
    return agent_llm(cfg), LLMClient(cfg.critic_llm)


# ---- nœuds ---------------------------------------------------------------------
def load_node(state: State):
    cfg = state["config"]
    ds = load_dataset(cfg.data_dir or None, cfg.max_history_days)
    s = ds.summary()
    lignes = f"{s['lignes']:,}".replace(",", " ")
    return {"dataset": ds, "critic_round": 0, "rejected": [], "critic_history": []}, (
        f"{lignes} lignes ({s['source']}, {s['frequence']}) du {s['debut']} au {s['fin']}")


def analysis_node(state: State):
    res = run_analysis(state["dataset"])
    return {"analysis": res}, f"{len(res.facts)} indicateurs calculés (KPI-xxx)"


def prediction_node(state: State):
    cfg = state["config"]
    res = run_prediction(state["dataset"], cfg.level, cfg.horizon)
    m = res.metrics
    txt = (f"WAPE {m['wape_modele_pct']:.1f} % vs référence {m['wape_reference_pct']:.1f} % "
           f"(horizon {res.horizon}, {m['plis']} plis)").replace(".", ",")
    return {"prediction": res}, f"{txt} ; {len(res.facts)} faits PRED"


def rag_node(state: State):
    retriever = Retriever(state["config"].docs_dir)
    facts = state["analysis"].facts + state["prediction"].facts
    docs, log = retrieve_context(retriever, facts)
    return {"retriever": retriever, "documents": docs, "rag_log": log}, (
        f"{len(log)} requêtes, {len(docs)} passages retenus sur {len(retriever.chunks)} ({retriever.mode})")


def recommendation_node(state: State):
    cfg = state["config"]
    llm, _ = _llms(cfg)
    facts = state["analysis"].facts + state["prediction"].facts
    docs = list(state["documents"])
    previous = state.get("recommendations") if state.get("critic_round", 0) > 0 else None
    recs, note = generate_recommendations(llm, facts, docs, state["retriever"],
                                          state["dataset"].period_label, previous)
    return {"recommendations": recs, "documents": docs}, f"{len(recs)} recommandations — {note}"


def critic_node(state: State):
    cfg = state["config"]
    _, critic_llm = _llms(cfg)
    facts = state["analysis"].facts + state["prediction"].facts
    rnd = state.get("critic_round", 0) + 1
    critic = Critic(facts, state["documents"], state["retriever"], critic_llm)
    recs = state["recommendations"]
    res = critic.review(recs, rnd)
    kept = [r for r in recs if r.status != "rejete"]
    rejected = state.get("rejected", []) + [r for r in recs if r.status == "rejete"]
    history = state.get("critic_history", []) + [{"tour": rnd, **res.counts}]
    c = res.counts
    return {"critique": res, "critic_round": rnd, "recommendations": kept, "rejected": rejected,
            "critic_history": history}, (
        f"tour {rnd} : {c['valide']} validées, {c['a_reviser']} à réviser, {c['rejete']} rejetées ({res.reviewer})")


def report_node(state: State):
    rep = build_report(state)
    return {"report": rep}, "rapport généré : " + ", ".join(Path(f).name for f in rep["files"].values())


def route_after_critic(state: State) -> str:
    """Reboucle vers l'agent de recommandation si des révisions sont demandées.

    En mode règles (sans LLM), les recommandations ne peuvent pas être réécrites :
    celles à réviser sont conservées et signalées comme non validées dans le rapport.
    """
    needs = any(r.status == "a_reviser" for r in state["recommendations"])
    can_revise = agent_llm(state["config"]).enabled
    if needs and can_revise and state["critic_round"] < state["config"].max_critic_rounds:
        return "recommandation"
    return "rapport"


def build_graph():
    g = StateGraph(State)
    g.add_node("chargement", _timed("Chargement des données", load_node))
    g.add_node("analyse", _timed("Agent d'analyse", analysis_node))
    g.add_node("prediction", _timed("Agent de prédiction", prediction_node))
    g.add_node("rag", _timed("Système RAG", rag_node))
    g.add_node("recommandation", _timed("Agent de recommandation", recommendation_node))
    g.add_node("critique", _timed("Agent critique", critic_node))
    g.add_node("rapport", _timed("Générateur de rapport", report_node))
    g.add_edge(START, "chargement")
    g.add_edge("chargement", "analyse")
    g.add_edge("chargement", "prediction")
    g.add_edge(["analyse", "prediction"], "rag")
    g.add_edge("rag", "recommandation")
    g.add_edge("recommandation", "critique")
    g.add_conditional_edges("critique", route_after_critic, ["recommandation", "rapport"])
    g.add_edge("rapport", END)
    return g.compile()


def run_pipeline(config: PipelineConfig | None = None,
                 on_step: Callable[[str, dict], Any] | None = None) -> State:
    """Exécute le graphe ; `on_step(nom_du_noeud, mise_a_jour)` permet d'afficher la progression."""
    config = config or PipelineConfig()
    graph = build_graph()
    state: dict = {"config": config, "trace": []}
    for chunk in graph.stream(state, stream_mode="updates"):
        for node, update in chunk.items():
            if not update:
                continue
            for k, v in update.items():
                state[k] = state.get(k, []) + v if k == "trace" else v
            if on_step:
                on_step(node, update)
    return state
