"""Exécution en ligne de commande du système multi-agents.

Exemples :
    python run_pipeline.py                                  # data/raw, LLM défini dans .env
    python run_pipeline.py --data data/raw --provider groq --critic-provider gemini
    python run_pipeline.py --data data/raw --provider ollama --model qwen3:8b --level store
"""
from __future__ import annotations

import argparse
import sys

from decision_system.config import PROVIDERS, LLMSettings, PipelineConfig
from decision_system.graph import run_pipeline


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # consoles Windows
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Système multi-agents d'aide à la décision")
    ap.add_argument("--data", default="data/raw", help="Dossier des CSV Kaggle (défaut : data/raw)")
    ap.add_argument("--level", choices=["category", "store"], default="category")
    ap.add_argument("--horizon", type=int, default=0, help="Horizon de prévision (0 = auto)")
    ap.add_argument("--history-days", type=int, default=730)
    ap.add_argument("--provider", choices=list(PROVIDERS), help="LLM des agents (défaut : .env)")
    ap.add_argument("--model", default="")
    ap.add_argument("--critic-provider", choices=list(PROVIDERS), help="LLM du critique (défaut : idem)")
    ap.add_argument("--critic-model", default="")
    ap.add_argument("--out", default="", help="Dossier de sortie des rapports")
    args = ap.parse_args()

    cfg = PipelineConfig(data_dir=args.data, level=args.level, horizon=args.horizon,
                         max_history_days=args.history_days)
    if args.provider:
        cfg.llm = LLMSettings.build(args.provider, args.model)
        if not args.critic_provider:
            cfg.critic_llm = cfg.llm
    if args.critic_provider:
        cfg.critic_llm = LLMSettings.build(args.critic_provider, args.critic_model)
    if args.out:
        cfg.output_dir = args.out

    def show(node, update):
        for t in update.get("trace", []):
            print(f"[{t['horodatage']}] {t['agent']:<26} {t['duree_s']:>6.2f}s  {t['resume']}")

    state = run_pipeline(cfg, on_step=show)
    print("\nRecommandations :")
    for r in state["recommendations"] + state.get("rejected", []):
        print(f"  {r.id} [{r.status:^9}] ({r.priority}) {r.title}  — preuves : {', '.join(r.evidence)}")
    print("\nFichiers :", *state["report"]["files"].values(), sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
