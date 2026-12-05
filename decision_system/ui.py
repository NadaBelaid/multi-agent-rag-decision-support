"""Composants visuels du tableau de bord (même thème que la présentation).

Palette : texte 2D2A4A, violet profond 4B3BA8, fond F5F2FF, accents violet 7C6CF0,
rose FF7FA8, menthe 2FC096, bleu ciel 4FB0F2, jaune FFB93B, pêche FF8A65,
texte secondaire 6B6890. Icônes : Font Awesome (SVG). Toute donnée dynamique
injectée en HTML est échappée.
"""
from __future__ import annotations

from html import escape

from .ui_icons import ICONS

TEXT, VIOLET, BG, MUTED, WHITE = "#2D2A4A", "#4B3BA8", "#F5F2FF", "#6B6890", "#FFFFFF"
ACCENT = {"violet": "#7C6CF0", "rose": "#FF7FA8", "menthe": "#2FC096", "bleu": "#4FB0F2",
          "jaune": "#FFB93B", "peche": "#FF8A65"}
FONT = "Calibri, Carlito, 'Segoe UI', Arial, sans-serif"
MONO = "'Courier New', Courier, monospace"

CSS = f"""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], .stMarkdown, .stCaption,
button, input, textarea, select, [data-baseweb] {{ font-family: {FONT} !important; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1380px; padding-top: 2rem; }}
[data-testid="stSidebar"] {{ background: {WHITE}; border-right: 1px solid #ebe6ff; }}
h1, h2, h3, h4 {{ color: {VIOLET}; font-weight: 700; }}
div[class*="st-key-card"] {{ background: {WHITE}; border-radius: 22px; padding: 18px 20px 14px 20px;
  box-shadow: 0 6px 20px rgba(75, 59, 168, 0.10); }}
[data-testid="stExpander"] details {{ border-radius: 16px; border: 1px solid #ebe6ff; background: {WHITE}; }}
[data-testid="stChatMessage"] {{ background: {WHITE}; border-radius: 18px; padding: 12px 16px;
  box-shadow: 0 4px 14px rgba(75, 59, 168, 0.08); }}
.ph {{ display: flex; align-items: center; gap: 14px; margin: 0 0 4px 0; }}
.ph h1 {{ margin: 0; padding: 0; font-size: 2rem; line-height: 1.2; }}
.sub {{ color: {MUTED}; font-size: 0.95rem; margin: 0 0 18px 0; }}
.dot {{ display: inline-flex; align-items: center; justify-content: center; border-radius: 50%;
  color: {WHITE}; flex: none; }}
.stat {{ background: {WHITE}; border-radius: 22px; padding: 16px 16px; display: flex; gap: 12px;
  align-items: center; box-shadow: 0 6px 20px rgba(75, 59, 168, 0.10); height: 142px; }}
.stat .v {{ font-size: 1.8rem; font-weight: 700; color: {VIOLET}; line-height: 1.1; }}
.stat .l {{ font-weight: 700; color: {TEXT}; font-size: 0.9rem; line-height: 1.25; margin-top: 2px; }}
.stat .c {{ color: {MUTED}; font-size: 0.78rem; line-height: 1.25; margin-top: 2px; }}
.ct {{ display: flex; align-items: center; gap: 10px; margin: 0 0 8px 0; }}
.ct span.t {{ font-weight: 700; color: {VIOLET}; font-size: 1.08rem; }}
.pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 12px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 700; color: {TEXT}; margin: 0 6px 4px 0; white-space: nowrap; }}
.mono {{ font-family: {MONO}; font-weight: 700; color: {ACCENT['violet']}; }}
.meta {{ color: {MUTED}; font-size: 0.82rem; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; }}
.meta span {{ display: inline-flex; align-items: center; gap: 5px; }}
.ev {{ display: flex; gap: 10px; align-items: flex-start; padding: 7px 0; border-bottom: 1px solid #f0ecff; }}
.ev:last-child {{ border-bottom: none; }}
.ev .txt {{ color: {TEXT}; font-size: 0.9rem; }}
.ev .doc {{ color: {MUTED}; font-size: 0.85rem; font-style: italic; margin-top: 2px; }}
.note {{ display: flex; gap: 8px; align-items: flex-start; color: {TEXT}; font-size: 0.88rem;
  background: #FFF6E6; border-radius: 12px; padding: 8px 12px; margin: 6px 0; }}
.prio {{ display: flex; gap: 12px; align-items: center; padding: 8px 0; border-bottom: 1px solid #f0ecff; }}
.prio:last-child {{ border-bottom: none; }}
.prio .t {{ font-weight: 700; color: {TEXT}; font-size: 0.92rem; }}
.prio .c {{ color: {MUTED}; font-size: 0.8rem; }}
.side-h {{ display: flex; align-items: center; gap: 8px; font-weight: 700; color: {VIOLET}; margin-top: 4px; }}
</style>
"""


def icon(name: str, size: int = 16, color: str | None = None) -> str:
    svg = ICONS[name].replace("height='1em'", f"height='{size}'").replace("width='1em'", f"width='{size}'")
    return f"<span style='display:inline-flex;color:{color}'>{svg}</span>" if color else svg


def dot(name: str, color: str, d: int = 44) -> str:
    return (f"<span class='dot' style='width:{d}px;height:{d}px;background:{color}'>"
            f"{icon(name, int(d * 0.46))}</span>")


def tint(color: str, alpha: float = 0.2) -> str:
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def pill(text: str, color: str, icon_name: str | None = None, solid: bool = False) -> str:
    bg = color if solid else tint(color, 0.2)
    ic = icon(icon_name, 12) if icon_name else ""
    return f"<span class='pill' style='background:{bg}'>{ic}{escape(str(text))}</span>"


def page_header(title: str, icon_name: str, color: str, subtitle: str = "") -> str:
    sub = f"<p class='sub'>{escape(subtitle)}</p>" if subtitle else "<div style='height:14px'></div>"
    return f"<div class='ph'>{dot(icon_name, color, 46)}<h1>{escape(title)}</h1></div>{sub}"


def card_title(title: str, icon_name: str, color: str) -> str:
    return f"<div class='ct'>{dot(icon_name, color, 30)}<span class='t'>{escape(title)}</span></div>"


def stat(value: str, label: str, caption: str, icon_name: str, color: str) -> str:
    return (f"<div class='stat'>{dot(icon_name, color, 44)}<div><div class='v'>{escape(value)}</div>"
            f"<div class='l'>{escape(label)}</div><div class='c'>{escape(caption)}</div></div></div>")


def plotly_layout(fig, height: int = 330, ytitle: str = ""):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=8, r=8, t=8, b=8),
                      hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=TEXT, size=13), yaxis_title=ytitle,
                      hoverlabel=dict(font_family=FONT),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    fig.update_xaxes(showgrid=False, linecolor="#e4defc")
    fig.update_yaxes(gridcolor="#efebff", zeroline=False)
    return fig
