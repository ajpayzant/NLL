"""Shared app state: data loading, model context, overrides (per visitor, in session), pricing helpers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nll import project as PJ  # noqa: E402
from nll.paths import LAKE, CURRENT_SEASON  # noqa: E402

TEAM_NAME = {"BUF": "Buffalo Bandits", "CGY": "Calgary Roughnecks", "COL": "Colorado Mammoth", "GA": "Georgia Swarm",
             "HFX": "Halifax Thunderbirds", "LV": "Las Vegas Desert Dogs", "OSH": "Oshawa FireWolves",
             "ROC": "Rochester Knighthawks", "SD": "San Diego Seals", "SSK": "Saskatchewan Rush", "TOR": "Toronto Rock",
             "VAN": "Vancouver Warriors"}
COLOR = {"BUF": "#F26522", "CGY": "#C8102E", "COL": "#7B2D3B", "GA": "#E31837", "HFX": "#0A2240", "LV": "#B4975A",
         "OSH": "#D1202F", "ROC": "#5B2C83", "SD": "#00A6A6", "SSK": "#00843D", "TOR": "#00205B", "VAN": "#1B365D"}
POS_NAME = {"F": "Forward", "T": "Transition", "D": "Defence", "G": "Goalie"}

CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1500px;}
h1 {font-weight: 750; letter-spacing: -0.02em;}
.sub {opacity:.68; font-size:.92rem; margin-bottom:1rem;}
.card {background: color-mix(in srgb, currentColor 3%, transparent); border:1px solid color-mix(in srgb, currentColor 13%, transparent);
       border-radius:14px; padding:16px 20px; margin-bottom:12px;}
.match {display:flex; align-items:center; justify-content:space-between; gap:16px;}
.team {display:flex; align-items:center; gap:12px; font-size:1.25rem; font-weight:700;}
.badge {display:inline-flex; align-items:center; justify-content:center; width:46px; height:46px; border-radius:12px;
        color:#fff; font-weight:800; font-size:.85rem;}
.score {font-size:2rem; font-weight:800; text-align:center; line-height:1;}
.score small {display:block; font-size:.72rem; font-weight:600; opacity:.6; margin-top:6px;}
.bar {display:flex; height:10px; border-radius:6px; overflow:hidden; margin-top:12px;}
.barlbl {display:flex; justify-content:space-between; font-size:.8rem; opacity:.75; margin-top:4px;}
.kpis {display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin-top:12px;}
@media (max-width: 900px) { .kpis {grid-template-columns:repeat(2,1fr) !important;} .match {flex-wrap:wrap;} }
.kpi {background: color-mix(in srgb, currentColor 5%, transparent); border:1px solid color-mix(in srgb, currentColor 12%, transparent);
      border-radius:10px; padding:8px 12px;}
.kpi .l {font-size:.7rem; opacity:.62; text-transform:uppercase; letter-spacing:.06em; font-weight:650;}
.kpi .v {font-size:1.15rem; font-weight:750; margin-top:2px;}
.note {font-size:.8rem; opacity:.7;}
</style>
"""


def header(title: str, sub: str = ""):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.markdown(f"<div class='sub'>{sub}</div>", unsafe_allow_html=True)


def _code_version() -> str:
    """Cache key: changes whenever the committed lake changes (each refresh commit)."""
    p = LAKE / "meta.parquet"
    return str(p.stat().st_mtime) if p.exists() else "0"


@st.cache_data(show_spinner=False)
def _tables(v: str):
    return PJ.load()


def tables():
    return _tables(_code_version())


@st.cache_data(show_spinner=False)
def _lake(name: str, v: str):
    p = LAKE / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def lake(name: str) -> pd.DataFrame:
    return _lake(name, _code_version())


@st.cache_resource(show_spinner="Loading ratings…")
def _ctx(v: str, asof: str):
    return PJ.Context(_tables(v), asof)


def ctx():
    asof = str(pd.Timestamp.now(tz="America/New_York").date())
    return _ctx(_code_version(), asof)


# ------------------------------------------------------------------------------------------------ overrides
def overrides() -> dict:
    """Per-visitor overrides kept in the session (and downloadable/uploadable as JSON)."""
    if "ov" not in st.session_state:
        p = ROOT / "data" / "overrides" / "overrides.json"
        st.session_state.ov = json.loads(p.read_text()) if p.exists() else {}
    return st.session_state.ov


def has_overrides() -> bool:
    ov = overrides()
    return bool(ov.get("players") or ov.get("goalie_sv") or any(ov.get("teams", {}).values()))


@st.cache_data(show_spinner="Simulating…", max_entries=64)
def _game_live(v: str, asof: str, home: str, away: str, ov_json: str):
    c = _ctx(v, asof)
    g = c.game(home, away, json.loads(ov_json), n_sims=20000)
    g.pop("sides", None)
    return g


def game_live(home, away):
    asof = str(pd.Timestamp.now(tz="America/New_York").date())
    return _game_live(_code_version(), asof, home, away, json.dumps(overrides(), sort_keys=True))


# ------------------------------------------------------------------------------------------------ pricing
def american(p: float) -> str:
    """True (no-margin) American odds."""
    if p is None or not np.isfinite(p) or p <= 0 or p >= 1:
        return "—"
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"+{100 * (1 - p) / p:.0f}"


def pct(p) -> str:
    return "—" if p is None or not np.isfinite(p) else f"{100 * p:.1f}%"


def badge(team: str) -> str:
    return f"<span class='badge' style='background:{COLOR.get(team, '#555')}'>{team}</span>"


def team_label(t: str) -> str:
    return TEAM_NAME.get(t, t)
