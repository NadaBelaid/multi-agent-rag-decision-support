"""Générateur de rapports automatiques (Markdown + HTML autonome + JSON)."""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import markdown as md
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .agents.critic import verify_numbers  # noqa: E402
from .facts import format_value  # noqa: E402
from .llm import LLMClient, agent_llm  # noqa: E402

# Palette de référence (skill dataviz) : bleu = réel, orange = prévision
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STATUS_LABEL = {"valide": "✅ Validée", "a_reviser": "⚠️ À réviser", "rejete": "⛔ Rejetée"}


# ---------------------------------------------------------------------------
# Graphiques (matplotlib, intégrés en base64 dans le HTML)
# ---------------------------------------------------------------------------
def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_sales(state) -> str:
    ds = state["dataset"]
    s = ds.sales.groupby("date")["sales"].sum()
    if ds.freq == "D":
        s = s.resample("W").sum()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(s.index, s.values, color=BLUE, linewidth=2)
    _style(ax, "Ventes totales hebdomadaires", state["analysis"].unit)
    return _png(fig)


def chart_forecast(state) -> str:
    p = state["prediction"]
    hist = p.history.groupby("date")["y"].sum()
    hist = hist.iloc[-(90 if p.freq == "D" else 26):]
    f = p.forecast.groupby("date")[["yhat", "lo", "hi"]].sum()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(hist.index, hist.values, color=BLUE, linewidth=2, label="Réel")
    ax.fill_between(f.index, f["lo"], f["hi"], color=ORANGE, alpha=0.18, linewidth=0,
                    label="Intervalle 80 % (somme des bornes)")
    ax.plot(f.index, f["yhat"], color=ORANGE, linewidth=2, linestyle="--", label="Prévision")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2, loc="upper left")
    _style(ax, f"Prévision des ventes totales — {p.horizon} prochaines périodes", state["analysis"].unit)
    return _png(fig)


def chart_promo(state) -> str | None:
    t = state["analysis"].tables.get("promotions")
    if t is None or t.empty:
        return None
    t = t.sort_values("uplift_pct")
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(t) + 1))
    ax.barh(t["category"], t["uplift_pct"], color=BLUE, height=0.6)
    for x, lab in ((5, "seuil inefficacité 5 %"), (10, "seuil efficacité 10 %")):
        ax.axvline(x, color=TEXT2, linewidth=1, linestyle=":")
        ax.text(x, len(t) - 0.4, f" {lab}", color=TEXT2, fontsize=7, va="bottom")
    for y, v in enumerate(t["uplift_pct"]):
        ax.text(v, y, f" {v:+.1f} %".replace(".", ","), va="center", fontsize=7, color=TEXT)
    _style(ax, "Hausse des ventes moyennes avec promotion vs sans", "")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    return _png(fig)


# ---------------------------------------------------------------------------
# Synthèse exécutive
# ---------------------------------------------------------------------------
def _fact(facts, metric, entity=None):
    return next((f for f in facts if f.details.get("metric") == metric
                 and (entity is None or f.details.get("entity") == entity)), None)


def executive_summary(state) -> tuple[str, str]:
    """Synthèse par modèle de phrases ; reformulée par le LLM si disponible (et vérifiée)."""
    facts = state["analysis"].facts + state["prediction"].facts
    recs = [r for r in state["recommendations"] if r.status == "valide"]
    lines = []
    for metric, label in (("growth_28d", "Sur les 28 derniers jours, les ventes globales évoluent de"),
                          ("growth_90d", "Sur 90 jours, l'évolution est de")):
        f = _fact(facts, metric, "global")
        if f:
            lines.append(f"{label} {format_value(f.value, f.unit)} ({f.id}).")
    fg = _fact(facts, "forecast_growth", "global")
    if fg:
        lines.append(f"Le modèle prévoit une évolution de {format_value(fg.value, fg.unit)} sur l'horizon de "
                     f"prévision ({fg.id}).")
    w, b = _fact(facts, "wape_model"), _fact(facts, "wape_baseline")
    if w and b:
        lines.append(f"Erreur de prévision (WAPE) : {format_value(w.value, w.unit)} contre "
                     f"{format_value(b.value, b.unit)} pour la référence naïve ({w.id}, {b.id}).")
    if recs:
        top = [r for r in recs if r.priority == "haute"] or recs
        lines.append(f"{len(recs)} recommandation(s) validée(s) par l'agent critique, dont en priorité : "
                     + " ; ".join(f"**{r.title}** ({r.id})" for r in top[:3]) + ".")
    template = " ".join(lines)

    llm = agent_llm(state["config"])
    if not llm.enabled:
        return template, "modèle de phrases"
    try:
        obj = llm.complete_json(
            "Tu rédiges la synthèse exécutive d'un rapport décisionnel pour un comité de direction. "
            "Utilise uniquement les chiffres fournis, recopiés à l'identique, et garde les identifiants entre "
            "parenthèses. 5 phrases maximum, en français. Réponds en JSON : {\"synthese\": \"...\"}",
            template + "\n\nRecommandations validées :\n"
            + "\n".join(f"- {r.id} [{r.priority}] {r.title} : {r.action}" for r in recs))
        text = str(obj.get("synthese", "")).strip()
        bad = verify_numbers(text, facts)
        if not text or bad:
            return template, f"modèle de phrases (synthèse LLM écartée : chiffres non vérifiables {bad})"
        return text, f"rédigée par {llm.name}, chiffres vérifiés"
    except Exception as exc:
        return template, f"modèle de phrases (LLM indisponible : {exc.__class__.__name__})"


# ---------------------------------------------------------------------------
# Construction du rapport
# ---------------------------------------------------------------------------
def _fr(x: float, dec: int = 1, suffix: str = "", sign: bool = False) -> str:
    """Nombre au format français : espace pour les milliers, virgule décimale."""
    txt = f"{x:{'+' if sign else ''},.{dec}f}".replace(",", " ").replace(".", ",")
    return txt + suffix


def _table(rows: list[dict]) -> str:
    if not rows:
        return "_Aucune donnée._\n"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(out) + "\n"


def _evidence_rows(rec, lookup) -> list[dict]:
    rows = []
    for e in rec.evidence:
        f = lookup.get(e)
        if f is None:
            rows.append({"Preuve": e, "Contenu": "introuvable", "Valeur": ""})
        elif f.kind == "document":
            txt = f.details.get("texte", "")
            rows.append({"Preuve": e, "Contenu": f"{f.label} — « {txt[:220]}{'…' if len(txt) > 220 else ''} »",
                         "Valeur": "document"})
        else:
            rows.append({"Preuve": e, "Contenu": f.label, "Valeur": format_value(f.value, f.unit)})
    return rows


def build_report(state) -> dict:
    cfg = state["config"]
    ds, an, pr = state["dataset"], state["analysis"], state["prediction"]
    facts = an.facts + pr.facts
    lookup = {f.id: f for f in facts + state["documents"]}
    for c in state["retriever"].chunks:
        lookup.setdefault(c.id, c.to_fact())
    recs = state["recommendations"]
    validated = [r for r in recs if r.status == "valide"]
    pending = [r for r in recs if r.status != "valide"] + state.get("rejected", [])
    summ = ds.summary()
    synthesis, synth_mode = executive_summary(state)
    now = time.strftime("%d/%m/%Y %H:%M")

    charts = {"ventes": chart_sales(state), "prevision": chart_forecast(state), "promo": chart_promo(state)}
    img = lambda key: f"\n![{key}](data:image/png;base64,{charts[key]})\n" if charts.get(key) else ""  # noqa: E731

    m = pr.metrics
    parts = [
        "# Rapport décisionnel automatique",
        f"_Généré le {now} par la plateforme multi-agents — source : **{summ['source']}**, "
        f"période du {summ['debut']} au {summ['fin']} — LLM : {agent_llm(cfg).name} ; "
        f"critique : {state['critique'].reviewer}._",
        "## 1. Synthèse exécutive", synthesis, f"_Synthèse : {synth_mode}._",
        "## 2. Données analysées",
        _table([{"Indicateur": k, "Valeur": v} for k, v in summ.items()]),
        "\n".join(f"- {n}" for n in ds.notes),
        img("ventes"),
        "## 3. Indicateurs clés (agent d'analyse)",
        _table([{"ID": f.id, "Indicateur": f.label, "Valeur": format_value(f.value, f.unit)} for f in an.facts]),
        img("promo"),
        "## 4. Prévisions (agent de prédiction)",
        f"Modèle : HistGradientBoostingRegressor global (une série = une {'catégorie' if pr.level == 'category' else 'magasin'}), "
        f"approche directe, horizon {pr.horizon} {ds.period_label}, validation par backtest sur {m['plis']} origines "
        "glissantes contre une référence naïve saisonnière.",
        _table([{"Métrique": "WAPE modèle", "Valeur": _fr(m['wape_modele_pct'], 2, " %")},
                {"Métrique": "WAPE référence naïve", "Valeur": _fr(m['wape_reference_pct'], 2, " %")},
                {"Métrique": "MAE", "Valeur": _fr(m['mae'], 1)},
                {"Métrique": "RMSE", "Valeur": _fr(m['rmse'], 1)},
                {"Métrique": "Biais", "Valeur": _fr(m['biais_pct'], 2, " %", sign=True)}]),
        img("prevision"),
        _table([{"Série": r.series, "WAPE modèle": _fr(r.wape_modele_pct, 1, " %"),
                 "WAPE référence": _fr(r.wape_reference_pct, 1, " %"),
                 "Évolution prévue": _fr(r.croissance_prevue_pct, 1, " %", sign=True)}
                for r in pr.series_metrics.itertuples()]),
        f"## 5. Recommandations validées ({len(validated)})",
    ]
    for r in validated:
        parts += [f"### {r.id} — {r.title}",
                  f"**Priorité :** {r.priority} · **Responsable :** {r.owner or '—'} · **Horizon :** {r.horizon or '—'} "
                  f"· **Confiance critique :** {r.confidence:.0%} · **Origine :** {r.origin}",
                  f"**Action.** {r.action}", f"**Justification.** {r.rationale}",
                  f"**Impact attendu.** {r.expected_impact}", "**Preuves vérifiables :**",
                  _table(_evidence_rows(r, lookup))]
        if r.critic_notes:
            parts.append("**Remarques du critique :**\n" + "\n".join(f"- {n}" for n in r.critic_notes))
    parts.append(f"## 6. Recommandations non validées ({len(pending)})")
    if pending:
        for r in pending:
            parts += [f"### {r.id} — {r.title} ({STATUS_LABEL.get(r.status, r.status)})", r.action,
                      "\n".join(f"- {n}" for n in r.critic_notes)]
    else:
        parts.append("Toutes les recommandations ont été validées par l'agent critique.")
    parts += [
        "## 7. Traçabilité des agents",
        _table([{"Agent": t["agent"], "Heure": t["horodatage"], "Durée (s)": t["duree_s"], "Résumé": t["resume"]}
                for t in state.get("trace", [])]),
        _table([{"Tour critique": h["tour"], "Validées": h["valide"], "À réviser": h["a_reviser"],
                 "Rejetées": h["rejete"]} for h in state.get("critic_history", [])]),
        f"Règles métier extraites automatiquement des documents : {state['critique'].policies or 'aucune'}.",
        "## 8. Méthodologie et limites",
        "- Tous les chiffres sont calculés par Pandas / scikit-learn ; les LLM ne font que rédiger et doivent citer "
        "les identifiants des faits (KPI-xxx, PRED-xxx, DOC-...).\n"
        "- L'effet promotionnel est une **association** (ventes moyennes avec vs sans promotion, magasin par magasin), "
        "pas un effet causal démontré : un test pilote/témoin est nécessaire avant toute généralisation.\n"
        "- Les ventes nulles magasin ouvert sont un **indicateur indirect** de rupture ; l'audit terrain confirme.\n"
        "- Les intervalles de prévision proviennent des résidus de validation (quantiles 10 %-90 %).\n"
        "- Les recommandations doivent être validées par un responsable métier avant exécution (plan stratégique).",
    ]
    markdown_text = "\n\n".join(p for p in parts if p)

    body = md.markdown(markdown_text, extensions=["tables"])
    html = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport décisionnel — {summ['source']} — {now}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1.2rem;color:{TEXT};line-height:1.55}}
h1{{font-size:1.7rem;border-bottom:3px solid {BLUE};padding-bottom:.4rem}} h2{{margin-top:2.2rem;font-size:1.3rem;color:#0e3d7e}}
h3{{font-size:1.05rem;margin-top:1.6rem;padding:.5rem .7rem;background:#f4f8fd;border-left:4px solid {BLUE}}}
table{{border-collapse:collapse;width:100%;font-size:.85rem;margin:.6rem 0}} th,td{{border-bottom:1px solid {GRID};padding:.35rem .5rem;text-align:left;vertical-align:top}}
th{{background:#fafafa;color:{TEXT2};font-weight:600}} img{{max-width:100%}} small,em{{color:{TEXT2}}}
@media print{{h3{{break-after:avoid}} table{{break-inside:avoid}}}}
</style></head><body>{body}</body></html>"""

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"html": str(out / "rapport_decisionnel.html"), "markdown": str(out / "rapport_decisionnel.md"),
             "json": str(out / "recommandations.json")}
    Path(files["html"]).write_text(html, encoding="utf-8")
    Path(files["markdown"]).write_text(markdown_text, encoding="utf-8")
    export = {"genere_le": now, "donnees": summ, "synthese": synthesis,
              "recommandations": [r.to_dict() for r in recs + state.get("rejected", [])],
              "preuves": {k: v.to_dict() for k, v in lookup.items()
                          if any(k in r.evidence for r in recs + state.get("rejected", []))}}
    Path(files["json"]).write_text(json.dumps(export, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"markdown": markdown_text, "html": html, "files": files, "synthese": synthesis, "charts": charts}
