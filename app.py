"""Tableau de bord BusinessDecisionAI (Streamlit) — même thème que la présentation.

Lancement : streamlit run app.py
Les LLM se configurent dans .env (ou les Secrets Colab), pas dans l'interface.
"""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from decision_system.assistant import Assistant, load_history, now_str, save_history
from decision_system.config import PipelineConfig
from decision_system.data.loader import has_data, import_uploads
from decision_system.facts import format_value
from decision_system.graph import run_pipeline
from decision_system.llm import LLMClient, agent_llm
from decision_system.ui import (ACCENT, CSS, MUTED, VIOLET, card_title, dot, icon, page_header, pill,
                                plotly_layout, stat, tint)

ROOT = Path(__file__).parent
st.set_page_config(page_title="BusinessDecisionAI", page_icon=str(ROOT / "assets" / "avatar_bot.png"), layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.logo(str(ROOT / "assets" / "logo.svg"), size="large")

A = ACCENT
STATUS = {"valide": ("Validée", A["menthe"], "check"), "a_reviser": ("À réviser", A["jaune"], "warning"),
          "rejete": ("Rejetée", A["rose"], "times")}
PRIO = {"haute": A["rose"], "moyenne": A["jaune"], "basse": A["bleu"]}
AV_USER, AV_BOT = str(ROOT / "assets" / "avatar_user.png"), str(ROOT / "assets" / "avatar_bot.png")


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def fmt_big(x: float) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:.2f} M".replace(".", ",")
    if abs(x) >= 1e3:
        return f"{x / 1e3:.1f} k".replace(".", ",")
    return f"{x:.0f}"


def pct(x: float, sign: bool = True) -> str:
    return (f"{x:+.1f} %" if sign else f"{x:.1f} %").replace(".", ",")


# ---------------------------------------------------------------------------
# Exécution des agents (mise en cache tant que les données et les LLM ne changent pas)
# ---------------------------------------------------------------------------
cfg = PipelineConfig()


def signature(c: PipelineConfig) -> tuple:
    files = tuple(sorted((p.name, p.stat().st_mtime, p.stat().st_size) for p in Path(c.data_dir).glob("*") if p.is_file()))
    return files, tuple((s.provider, s.model, bool(s.api_key)) for s in (c.llm, c.critic_llm))


@st.cache_resource(show_spinner=False)
def run_agents(_cfg: PipelineConfig, sig: tuple):
    return run_pipeline(_cfg)


@st.cache_resource(show_spinner=False)
def get_assistant(_state, sig: tuple):
    return Assistant(_state, agent_llm(_state["config"]))


if not has_data(cfg.data_dir):
    html(page_header("BusinessDecisionAI", "upload", VIOLET,
                     "Importez le jeu de données Kaggle « Store Sales – Time Series Forecasting » (Favorita) "
                     "ou « Walmart Store Sales Forecasting » pour lancer les agents."))
    with st.container(key="card-import"):
        up = st.file_uploader("Archive Kaggle (.zip) ou fichiers CSV", accept_multiple_files=True, type=["zip", "csv"])
        if up and st.button("Importer et lancer l'analyse", type="primary", icon=":material/upload:"):
            import_uploads([(f.name, f.getvalue()) for f in up], cfg.data_dir)
            st.rerun()
    st.stop()

try:
    with st.spinner("Les agents analysent les données… (1 à 2 minutes au premier lancement)"):
        sig = signature(cfg)
        state = run_agents(cfg, sig)
except Exception as exc:
    st.error(f"L'analyse a échoué : {exc}")
    st.stop()

ds, an, pr = state["dataset"], state["analysis"], state["prediction"]
recs = state["recommendations"] + state.get("rejected", [])
validated = [r for r in recs if r.status == "valide"]
facts = an.facts + pr.facts
lookup = {f.id: f for f in facts + state["documents"]}
for c in state["retriever"].chunks:
    lookup.setdefault(c.id, c.to_fact())
summ = ds.summary()
unit, per = an.unit, ds.period_label
DATA_CAPTION = (f"Données {ds.source.capitalize()} du {summ['debut']} au {summ['fin']} · {summ['magasins']} magasins · "
                f"{summ['categories']} familles · {summ['lignes']:,} lignes").replace(",", " ")


def fact(metric: str, entity: str | None = "global", dim: str | None = None):
    for f in facts:
        if f.details.get("metric") != metric or f.value is None or (dim and f.details.get("dim") != dim):
            continue
        if entity is None or f.details.get("entity", "global") == entity:
            return f
    return None


# ---------------------------------------------------------------------------
# Filtres (barre latérale)
# ---------------------------------------------------------------------------
stores_all = sorted(ds.sales["store"].unique(), key=lambda s: int(re.sub(r"\D", "", s) or 0))
cats_all = sorted(ds.sales["category"].unique())


def filtered_sales() -> pd.DataFrame:
    df = ds.sales
    if st.session_state.get("f_stores"):
        df = df[df["store"].isin(st.session_state.f_stores)]
    if st.session_state.get("f_cats"):
        df = df[df["category"].isin(st.session_state.f_cats)]
    return df


def filters_note() -> None:
    s, c = st.session_state.get("f_stores") or [], st.session_state.get("f_cats") or []
    if s or c:
        html(f"<div class='meta'><span>{icon('filter', 12)} Filtres actifs — magasins : "
             f"{escape(', '.join(s) or 'tous')} · familles : {escape(', '.join(c) or 'toutes')}</span></div>")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def sales_chart(df: pd.DataFrame, height: int = 300) -> None:
    s = df.groupby("date")["sales"].sum()
    if ds.freq == "D":
        s = s.resample("W").sum()
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=A["violet"], width=2.5),
                               fill="tozeroy", fillcolor=tint(A["violet"], 0.12), name="Ventes",
                               hovertemplate="%{y:,.0f}<extra></extra>"))
    st.plotly_chart(plotly_layout(fig, height, unit), width="stretch", config={"displayModeBar": False})


def page_cockpit():
    html(page_header("Cockpit", "gauge", VIOLET, DATA_CAPTION))
    ft, fg, g90 = fact("forecast_total", None), fact("forecast_growth"), fact("growth_90d")
    m = pr.metrics
    cards = [
        (fmt_big(ft.value) if ft else "—", f"Ventes prévues · {pr.horizon} {per}",
         f"{pct(fg.value)} vs {pr.horizon} derniers {per}" if fg else "", "chart_line", A["menthe"]),
        (pct(g90.value) if g90 else "—", "Croissance sur 90 jours", "vs 90 jours précédents", "calendar", A["bleu"]),
        (f"{len(validated)} / {len(recs)}", "Recommandations validées", "par l'agent critique", "user_check", A["rose"]),
        (pct(m["wape_modele_pct"], False), "Erreur de prévision", f"référence : {pct(m['wape_reference_pct'], False)}",
         "bullseye", A["jaune"]),
    ]
    for col, cd in zip(st.columns(4), cards):
        with col:
            html(stat(*cd))
    st.write("")
    with st.container(key="card-synthese"):
        html(card_title("Synthèse", "quote", A["violet"]))
        st.markdown(state["report"]["synthese"])
    st.write("")
    left, right = st.columns([7, 5], gap="medium")
    with left, st.container(key="card-trend"):
        html(card_title("Ventes hebdomadaires", "chart_line", A["violet"]))
        filters_note()
        sales_chart(filtered_sales(), 300)
    with right, st.container(key="card-prio"):
        html(card_title("Recommandations prioritaires", "flag", A["peche"]))
        top = [r for r in validated if r.priority == "haute"] or validated
        items = "".join(
            f"<div class='prio'>{dot('lightbulb', A['peche'], 32)}<div><div class='t'>{escape(r.id)} · {escape(r.title)}</div>"
            f"<div class='c'>{escape(r.owner or '')} · {escape(r.horizon or '')}</div></div></div>" for r in top[:4])
        html(items or "<div class='c'>Aucune recommandation validée.</div>")


def page_assistant():
    html(page_header("Assistant décisionnel", "comments", A["violet"],
                     "Posez vos questions : les réponses s'appuient uniquement sur les résultats des agents, citent "
                     "leurs sources, et les chiffres sont vérifiés automatiquement."))
    hist_path = Path(cfg.output_dir) / "historique_chat.json"
    if "chat" not in st.session_state:
        st.session_state.chat = load_history(hist_path)
    assistant = get_assistant(state, sig)

    top = st.columns([6, 2, 2])
    with top[0]:
        html(f"<div class='meta'><span>{icon('microchip', 13)} Modèle : {escape(agent_llm(cfg).name)}</span>"
             f"<span>{icon('list', 13)} {len(st.session_state.chat) // 2} question(s) dans l'historique</span></div>")
    top[1].download_button("Historique", json.dumps(st.session_state.chat, ensure_ascii=False, indent=1),
                           "historique_chat.json", "application/json", width="stretch", icon=":material/download:")
    if top[2].button("Effacer", width="stretch", icon=":material/delete:"):
        st.session_state.chat = []
        save_history(hist_path, [])
        st.rerun()

    def _use_suggestion():
        st.session_state.pending_q = st.session_state.sugg
        st.session_state.sugg = None

    st.pills("Suggestions", ["Quels magasins sont en recul ?", "Quel est le pic de demande prévu ?",
                             "Quelles familles réagissent le plus aux promotions ?",
                             "Quelles sont les recommandations prioritaires ?",
                             "Quelle est la remise maximale autorisée ?"],
             key="sugg", label_visibility="collapsed", on_change=_use_suggestion)

    for msg in st.session_state.chat:
        user = msg["role"] == "user"
        with st.chat_message(msg["role"], avatar=AV_USER if user else AV_BOT):
            st.markdown(msg["content"])
            meta = f"<span>{icon('clock', 12)} {escape(msg['time'])}</span>"
            if not user:
                ok = msg.get("verifie")
                meta += (f"<span>{icon('microchip', 12)} {escape(str(msg.get('mode', '')))}</span>"
                         f"<span>{escape(str(msg.get('duree_s', '')))} s</span>"
                         + pill("Chiffres vérifiés" if ok else "À vérifier", A["menthe"] if ok else A["jaune"],
                                "check" if ok else "warning"))
            html(f"<div class='meta'>{meta}</div>")
            for p in msg.get("problemes", []):
                html(f"<div class='note'>{icon('warning', 14, A['jaune'])}<span>{escape(p)}</span></div>")
            if not user and msg.get("sources"):
                with st.expander(f"Sources consultées ({len(msg['sources'])})", icon=":material/menu_book:"):
                    html("".join(f"<div class='ev'><span class='txt'>{escape(assistant.describe(s))}</span></div>"
                                 for s in msg["sources"]))

    question = st.chat_input("Posez votre question…") or st.session_state.pop("pending_q", None)
    if question:
        history = list(st.session_state.chat)
        st.session_state.chat.append({"role": "user", "content": question, "time": now_str()})
        with st.spinner("L'assistant consulte les résultats des agents…"):
            res = assistant.answer(question, history)
        st.session_state.chat.append({"role": "assistant", "time": now_str(), **res})
        save_history(hist_path, st.session_state.chat)
        st.rerun()


def evidence_html(ids: list[str]) -> str:
    rows = []
    for e in ids:
        f = lookup.get(e)
        if f is None:
            rows.append(f"<div class='ev'>{icon('times', 16, A['rose'])}<span class='mono'>{escape(e)}</span>"
                        f"<span class='txt'>introuvable</span></div>")
        elif f.kind == "document":
            rows.append(f"<div class='ev'>{icon('file', 16, A['jaune'])}<div><span class='mono'>{escape(e)}</span> "
                        f"<span class='txt'>{escape(f.label)}</span><div class='doc'>« {escape(f.details.get('texte', ''))} »</div></div></div>")
        else:
            col = A["bleu"] if f.kind == "kpi" else A["menthe"]
            rows.append(f"<div class='ev'>{icon('chart_bar' if f.kind == 'kpi' else 'chart_line', 16, col)}<div>"
                        f"<span class='mono'>{escape(e)}</span> <span class='txt'>{escape(f.label)} = "
                        f"<b>{escape(format_value(f.value, f.unit))}</b></span></div></div>")
    return "".join(rows)


def page_recommendations():
    html(page_header("Recommandations · Agents 3 & 4", "lightbulb", A["peche"],
                     "L'agent 3 propose des actions en citant ses preuves ; l'agent 4 vérifie que les preuves existent, "
                     "que les chiffres sont exacts et que les règles internes sont respectées."))
    n = {k: sum(r.status == k for r in recs) for k in STATUS}
    cards = [(str(len(recs)), "Générées", "par l'agent 3", "lightbulb", A["peche"]),
             (str(n["valide"]), "Validées", "par l'agent 4", "check", A["menthe"]),
             (str(n["a_reviser"]), "À réviser", "après révision", "warning", A["jaune"]),
             (str(n["rejete"]), "Rejetées", "écartées", "times", A["rose"])]
    for col, cd in zip(st.columns(4), cards):
        with col:
            html(stat(*cd))
    rounds = " · ".join(f"tour {h['tour']} : {h['valide']} validée(s), {h['a_reviser']} à réviser, {h['rejete']} rejetée(s)"
                        for h in state.get("critic_history", []))
    html(f"<div class='meta' style='margin:12px 0 6px'><span>{icon('user_check', 13)} "
         f"{escape(state['critique'].reviewer)}</span><span>{escape(rounds)}</span></div>")

    order = {"valide": 0, "a_reviser": 1, "rejete": 2}
    for r in sorted(recs, key=lambda r: (order[r.status], r.id)):
        label, color, ic = STATUS[r.status]
        with st.container(key=f"card-rec-{r.id}"):
            html(f"<div class='ct'>{dot(ic, color, 34)}<span class='t'>{escape(r.id)} — {escape(r.title)}</span></div>"
                 + pill(label, color, ic) + pill(f"Priorité {r.priority}", PRIO.get(r.priority, A["violet"]), "flag")
                 + pill(f"Confiance {r.confidence or 0:.0%}", A["violet"], "shield"))
            st.markdown(f"**Action.** {r.action}")
            st.markdown(f"**Justification.** {r.rationale}")
            html(f"<div class='meta'><span>{icon('bullseye', 12)} {escape(r.expected_impact)}</span>"
                 f"<span>{icon('user', 12)} {escape(r.owner or '—')}</span>"
                 f"<span>{icon('clock', 12)} {escape(r.horizon or '—')}</span></div>")
            for note in r.critic_notes:
                html(f"<div class='note'>{icon('warning', 14, A['jaune'])}<span>{escape(note)}</span></div>")
            with st.expander(f"Preuves vérifiables ({len(r.evidence)})", icon=":material/verified:"):
                html(evidence_html(r.evidence))
        st.write("")


def page_forecast():
    m = pr.metrics
    html(page_header("Prévisions · Agent 2", "chart_line", A["menthe"],
                     f"Modèle de gradient boosting (scikit-learn), horizon {pr.horizon} {per}, validé sur "
                     f"{m['plis']} périodes passées et comparé à une méthode naïve (même jour de la semaine précédente)."))
    gain = (1 - m["wape_modele_pct"] / m["wape_reference_pct"]) * 100 if m["wape_reference_pct"] else 0
    cards = [(pct(m["wape_modele_pct"], False), "Erreur du modèle", "WAPE sur la validation", "bullseye", A["menthe"]),
             (pct(m["wape_reference_pct"], False), "Erreur de la référence", "méthode naïve", "chart_bar", A["bleu"]),
             (pct(gain, False), "Erreurs en moins", "modèle vs référence", "arrow_down", A["violet"])]
    for col, cd in zip(st.columns(3), cards):
        with col:
            html(stat(*cd))
    st.write("")
    label = "Famille" if pr.level == "category" else "Magasin"
    with st.container(key="card-forecast"):
        html(card_title("Historique et prévision", "chart_line", A["menthe"]))
        pick = st.selectbox(label, ["Total"] + list(pr.series_metrics["series"]))
        if pick == "Total":
            h = pr.history.groupby("date")["y"].sum()
            f = pr.forecast.groupby("date")[["yhat", "lo", "hi"]].sum()
            v = pr.validation.groupby("date")[["yhat"]].sum().reset_index()
        else:
            h = pr.history[pr.history["series"] == pick].set_index("date")["y"]
            f = pr.forecast[pr.forecast["series"] == pick].set_index("date")
            v = pr.validation[pr.validation["series"] == pick]
        h = h.iloc[-(120 if ds.freq == "D" else 52):]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h.index, y=h.values, name="Réel", mode="lines", line=dict(color=A["violet"], width=2.5)))
        fig.add_trace(go.Scatter(x=v["date"], y=v["yhat"], name="Prévision sur le passé (validation)", mode="lines",
                                 line=dict(color=A["menthe"], width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=list(f.index) + list(f.index[::-1]), y=list(f["hi"]) + list(f["lo"][::-1]),
                                 fill="toself", fillcolor=tint(A["rose"], 0.18), line=dict(width=0),
                                 name="Intervalle 80 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.index, y=f["yhat"], name="Prévision", mode="lines",
                                 line=dict(color=A["rose"], width=2.5, dash="dash")))
        st.plotly_chart(plotly_layout(fig, 400, unit), width="stretch", config={"displayModeBar": False})
    st.write("")
    with st.container(key="card-fc-table"):
        html(card_title(f"Prévision par {label.lower()}", "list", A["menthe"]))
        t = pr.series_metrics.rename(columns={
            "series": label, "wape_modele_pct": "Erreur modèle (%)", "wape_reference_pct": "Erreur référence (%)",
            "ventes_dernieres_periodes": f"Ventes {pr.horizon} derniers {per}",
            "prevision_periodes_suivantes": f"Prévision {pr.horizon} prochains {per}",
            "croissance_prevue_pct": "Évolution prévue (%)"})
        st.dataframe(t.round(1), hide_index=True, width="stretch",
                     column_config={"Évolution prévue (%)": st.column_config.NumberColumn(format="%+.1f %%")})


def bar_chart(y, x, colors, hover, height=380, vlines=()):
    fig = go.Figure(go.Bar(x=x, y=y, orientation="h", marker=dict(color=colors, cornerradius=6), hovertemplate=hover))
    for xv, lab in vlines:
        fig.add_vline(x=xv, line_dash="dot", line_color=MUTED, annotation_text=lab, annotation_font_color=MUTED)
    st.plotly_chart(plotly_layout(fig, height), width="stretch", config={"displayModeBar": False})


def page_analysis():
    html(page_header("Analyse descriptive · Agent 1", "chart_bar", A["bleu"],
                     "Indicateurs calculés avec Pandas : croissance, contribution des magasins et des familles, "
                     "promotions, saisonnalité, ruptures probables et anomalies."))
    df = filtered_sales()
    g28, g90 = fact("growth_28d"), fact("growth_90d")
    recul = int((an.tables["magasins"]["croissance_90j_pct"] <= -5).sum())
    cards = [(pct(g28.value) if g28 else "—", "Croissance 28 jours", "vs 28 jours précédents", "calendar", A["bleu"]),
             (pct(g90.value) if g90 else "—", "Croissance 90 jours", "vs 90 jours précédents", "calendar", A["violet"]),
             (str(recul), "Magasins en recul", "plus de 5 % sur 90 jours", "store", A["rose"]),
             (fmt_big(df["sales"].sum()), "Ventes de la sélection", "selon les filtres", "filter", A["menthe"])]
    for col, cd in zip(st.columns(4), cards):
        with col:
            html(stat(*cd))
    st.write("")
    with st.container(key="card-an-trend"):
        html(card_title("Ventes hebdomadaires", "chart_line", A["violet"]))
        filters_note()
        sales_chart(df, 260)
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card-fam"):
        html(card_title("Ventes par famille (top 15)", "tags", A["bleu"]))
        fam = df.groupby("category")["sales"].sum().sort_values().tail(15)
        bar_chart(fam.index, fam.values, A["violet"], "%{y} : %{x:,.0f}<extra></extra>", 420)
    with right, st.container(key="card-store"):
        html(card_title("Croissance sur 90 jours (15 magasins les plus faibles)", "store", A["rose"]))
        g = an.tables["magasins"].dropna(subset=["croissance_90j_pct"]).sort_values("croissance_90j_pct").head(15)
        bar_chart(g["store"], g["croissance_90j_pct"],
                  [A["rose"] if x <= -5 else A["violet"] for x in g["croissance_90j_pct"]],
                  "%{y} : %{x:+.1f} %<extra></extra>", 420, [(-5, "seuil −5 %")])
    st.write("")
    left, right = st.columns(2, gap="medium")
    promo = an.tables.get("promotions")
    if promo is not None and not promo.empty:
        with left, st.container(key="card-promo"):
            html(card_title("Ventes avec promotion vs sans (écart en %)", "tags", A["jaune"]))
            p = promo.sort_values("uplift_pct")
            bar_chart(p["category"], p["uplift_pct"], A["violet"], "%{y} : %{x:+.1f} %<extra></extra>", 380,
                      [(5, "5 %"), (10, "10 %")])
    wd = an.tables.get("jours_semaine")
    if wd is not None:
        with right, st.container(key="card-week"):
            html(card_title("Écart des ventes par jour de la semaine (%)", "calendar", A["bleu"]))
            fig = go.Figure(go.Bar(x=wd["jour"], y=wd["indice_pct"], hovertemplate="%{x} : %{y:+.1f} %<extra></extra>",
                                   marker=dict(color=[A["violet"] if v >= 0 else A["rose"] for v in wd["indice_pct"]],
                                               cornerradius=6)))
            st.plotly_chart(plotly_layout(fig, 380), width="stretch", config={"displayModeBar": False})
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card-rupt"):
        html(card_title("Ruptures probables", "warning", A["jaune"]))
        html("<div class='meta'>Part des jours sans vente alors que le magasin est ouvert (entre 5 % et 50 %).</div>")
        st.dataframe(an.tables["ruptures"].head(20).round(1), hide_index=True, width="stretch")
    with right, st.container(key="card-anom"):
        html(card_title("Anomalies", "search", A["rose"]))
        html("<div class='meta'>Ventes d'un magasin ≥ 3 fois sa médiane glissante sur 15 périodes.</div>")
        st.dataframe(an.tables["anomalies"].round(1), hide_index=True, width="stretch")
    st.write("")
    with st.expander(f"Tous les indicateurs calculés ({len(an.facts)})", icon=":material/table_chart:"):
        st.dataframe(pd.DataFrame([{"ID": f.id, "Indicateur": f.label, "Valeur": format_value(f.value, f.unit)}
                                   for f in an.facts]), hide_index=True, width="stretch")


def page_report():
    rep = state["report"]
    html(page_header("Rapport exécutif", "report", VIOLET, "Rapport généré automatiquement à partir des résultats des agents."))
    with st.container(key="card-rep-synth"):
        html(card_title("Synthèse", "quote", A["violet"]))
        st.markdown(rep["synthese"])
    st.write("")
    c = st.columns([2, 2.4, 3.6])
    c[0].download_button("Rapport (HTML)", rep["html"].encode(), "rapport_decisionnel.html", "text/html",
                         width="stretch", type="primary", icon=":material/download:")
    c[1].download_button("Recommandations (JSON)",
                         Path(rep["files"]["json"]).read_text(encoding="utf-8").encode(), "recommandations.json",
                         "application/json", width="stretch", icon=":material/data_object:")
    with st.container(key="card-report", height=760):
        st.markdown(re.sub(r"!\[[^\]]*\]\(data:image[^)]*\)", "", rep["markdown"]))


def page_pipeline():
    html(page_header("Pipeline des agents", "diagram", VIOLET,
                     "Comment les agents coopèrent (LangGraph) et ce que chacun a produit lors de cette analyse."))
    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(key="card-graph"):
        html(card_title("Graphe des agents", "diagram", A["violet"]))
        st.graphviz_chart("""
digraph G { rankdir=TB; bgcolor="transparent"; nodesep=0.6; ranksep=0.32;
 node [shape=box, style="rounded,filled", fontname="Calibri", fontsize=14, margin="0.22,0.08", color="#E4DEFC", fillcolor="#FFFFFF", fontcolor="#2D2A4A"];
 edge [color="#7C6CF0", penwidth=1.6, arrowsize=0.7];
 data [label="Données", fillcolor="#EFEBFF"];
 a1 [label="Agent 1\\nAnalyse", fillcolor="#E3F1FD"]; a2 [label="Agent 2\\nPrédiction", fillcolor="#DDF6EC"];
 rag [label="RAG", fillcolor="#FFF2D9"]; a3 [label="Agent 3\\nRecommandation", fillcolor="#FFE8E1"];
 a4 [label="Agent 4\\nCritique", fillcolor="#FFE5EE"]; out [label="Tableau de bord\\n+ rapport", fillcolor="#EFEBFF"];
 data -> a1; data -> a2; a1 -> rag; a2 -> rag; rag -> a3; a3 -> a4;
 a4 -> a3 [label=" révision", fontsize=10, fontcolor="#FF7FA8", color="#FF7FA8", style=dashed]; a4 -> out; }""",
                          width="content")
    with right, st.container(key="card-models"):
        html(card_title("Configuration", "microchip", A["peche"]))
        rows = [("database", A["violet"], "Données", f"{summ['source'].capitalize()} · {summ['debut']} → {summ['fin']}"),
                ("lightbulb", A["peche"], "Agent 3 et rapport", agent_llm(cfg).name),
                ("user_check", A["rose"], "Agent 4 (critique)", LLMClient(cfg.critic_llm).name),
                ("search", A["jaune"], "RAG", f"{len(state['retriever'].chunks)} passages · {state['retriever'].mode}")]
        html("".join(f"<div class='prio'>{dot(ic, col, 30)}<div><div class='t'>{escape(t)}</div>"
                     f"<div class='c'>{escape(v)}</div></div></div>" for ic, col, t, v in rows))
        if st.button("Relancer l'analyse", icon=":material/refresh:", width="stretch"):
            run_agents.clear()
            get_assistant.clear()
            st.rerun()
    st.write("")
    with st.container(key="card-trace"):
        html(card_title("Exécution des agents", "list", A["violet"]))
        st.dataframe(pd.DataFrame(state["trace"]).rename(columns={"agent": "Agent", "duree_s": "Durée (s)",
                                                                  "resume": "Résultat", "horodatage": "Heure"}),
                     hide_index=True, width="stretch")
    st.write("")
    with st.expander("Recherches du RAG dans les documents métier", icon=":material/menu_book:"):
        st.dataframe(pd.DataFrame(state["rag_log"]).rename(columns={"requete": "Requête", "resultats": "Passages trouvés"}),
                     hide_index=True, width="stretch")


pages = [
    st.Page(page_cockpit, title="Cockpit", icon=":material/space_dashboard:", default=True),
    st.Page(page_assistant, title="Assistant décisionnel", icon=":material/forum:", url_path="assistant"),
    st.Page(page_recommendations, title="Recommandations · Agents 3 & 4", icon=":material/fact_check:", url_path="recommandations"),
    st.Page(page_forecast, title="Prévisions · Agent 2", icon=":material/trending_up:", url_path="previsions"),
    st.Page(page_analysis, title="Analyse descriptive · Agent 1", icon=":material/bar_chart:", url_path="analyse"),
    st.Page(page_report, title="Rapport exécutif", icon=":material/description:", url_path="rapport"),
    st.Page(page_pipeline, title="Pipeline des agents", icon=":material/account_tree:", url_path="pipeline"),
]
nav = st.navigation(pages, position="sidebar", expanded=True)
with st.sidebar:
    html(f"<div class='side-h'>{dot('filter', A['violet'], 26)} Filtres</div>")
    st.multiselect("Magasins", stores_all, key="f_stores", placeholder="Tous les magasins")
    st.multiselect("Familles", cats_all, key="f_cats", placeholder="Toutes les familles")
    html("<div class='meta'>Appliqués aux graphiques du cockpit et de l'analyse descriptive.</div>")
nav.run()
