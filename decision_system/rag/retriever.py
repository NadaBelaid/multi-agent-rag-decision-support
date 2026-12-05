"""Système RAG : indexation et recherche dans les documents métier.

* Découpage : une section Markdown (titre « ## ») = un passage.
* Recherche lexicale TF-IDF (scikit-learn), sans dépendance ni téléchargement.
* Option : recherche hybride avec des embeddings Ollama (ex. bge-m3) si
  ``EMBEDDINGS_PROVIDER=ollama`` ; repli automatique sur TF-IDF en cas d'échec.

Chaque passage récupéré devient un ``Fact`` de type « document » (DOC-...),
citable par les recommandations et vérifiable par l'agent critique.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..facts import Fact

FRENCH_STOPWORDS = """
a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me même mes
moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un
une vos votre vous c d j l m n s t y été être avoir ai as avons avez ont est sont fait plus moins
ete etre meme cette cet doit doivent peut peuvent afin lors entre sans sous chaque toute tout tous toutes ainsi
""".split()


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    section: str
    text: str

    def to_fact(self, score: float | None = None) -> Fact:
        return Fact(self.id, "document", f"{self.title} — {self.section}", None, "",
                    scope="document", source=f"business_docs/{self.doc}.md",
                    details={"texte": self.text, "score": None if score is None else round(score, 3)})


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.+)$", raw, re.M)
        title = title_match.group(1).strip() if title_match else path.stem
        sections = re.split(r"^##\s+", raw, flags=re.M)[1:]
        for i, sec in enumerate(sections, start=1):
            heading, _, body = sec.partition("\n")
            body = " ".join(body.split())
            if body:
                chunks.append(Chunk(f"DOC-{path.stem}-{i}", path.stem, title, heading.strip(), body))
    return chunks


class Retriever:
    def __init__(self, docs_dir: str | Path):
        self.chunks = load_chunks(docs_dir)
        if not self.chunks:
            raise FileNotFoundError(f"Aucun document Markdown trouvé dans {docs_dir}")
        corpus = [f"{c.title} {c.section} {c.section} {c.text}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                          stop_words=FRENCH_STOPWORDS, ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus)
        self.mode = "tfidf"
        self.embeddings = None
        if os.getenv("EMBEDDINGS_PROVIDER", "").lower() == "ollama":
            try:
                self.embeddings = self._embed(corpus)
                self.mode = "hybride (TF-IDF + embeddings Ollama)"
            except Exception as exc:  # serveur absent, modèle non téléchargé...
                self.mode = f"tfidf (embeddings indisponibles : {exc.__class__.__name__})"

    @staticmethod
    def _embed(texts: list[str]) -> np.ndarray:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("EMBEDDINGS_MODEL", "bge-m3")
        req = urllib.request.Request(f"{base}/api/embed",
                                     data=json.dumps({"model": model, "input": texts}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            vecs = np.array(json.loads(resp.read())["embeddings"], dtype=float)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        if self.embeddings is not None:
            q = self._embed([query])[0]
            scores = 0.5 * scores + 0.5 * (self.embeddings @ q)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)


def build_queries(facts: list[Fact]) -> list[str]:
    """Requêtes RAG dérivées des constats de l'analyse et de la prévision."""
    queries = [
        "politique promotionnelle efficacité minimale remise maximale",
        "réapprovisionnement fondé sur la prévision stock de sécurité",
        "détection des ruptures de stock ventes nulles audit",
        "magasins sous-performants recul des ventes plan d'action",
        "catégories en déclin revue de catégorie",
        "planification des effectifs jours de pic saisonnalité hebdomadaire",
        "jours fériés effectifs commandes anticipées",
        "anomalies qualité des données traitement",
        "objectifs de croissance catégories prioritaires",
        "qualité de la prévision modèle WAPE méthode naïve",
    ]
    for f in facts:
        if f.details.get("metric") in ("growth_90d", "forecast_growth") and f.value is not None \
                and abs(f.value) >= 5 and f.details.get("entity") not in (None, "global"):
            sens = "hausse croissance" if f.value > 0 else "recul déclin baisse"
            queries.append(f"{f.details['entity']} {sens} des ventes")
    return list(dict.fromkeys(queries))


def retrieve_context(retriever: Retriever, facts: list[Fact], k: int = 2) -> tuple[list[Fact], list[dict]]:
    """Exécute les requêtes, déduplique et renvoie (passages en tant que faits, journal des requêtes)."""
    best: dict[str, float] = {}
    log = []
    for q in build_queries(facts):
        hits = retriever.search(q, k)
        log.append({"requete": q, "resultats": [f"{c.id} ({s:.2f})" for c, s in hits]})
        for c, s in hits:
            best[c.id] = max(best.get(c.id, 0.0), s)
    docs = [retriever.get(cid).to_fact(score) for cid, score in
            sorted(best.items(), key=lambda kv: -kv[1])]
    return docs, log
