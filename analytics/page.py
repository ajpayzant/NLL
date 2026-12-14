"""Page setup shared by every Analytics page: design system, sidebar, cross-page selection, small widgets."""
from __future__ import annotations

import os
import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "projections"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import ui  # noqa: E402  (projections/ui.py: the same design system as the PLL tools)
from analytics import data as D  # noqa: E402
from nll.brand import COLOR, LEAGUE_LOGO, LOGO, TEAM_NAME, logo, team_chip  # noqa: E402,F401

PAGES: dict = {}          # filled by analytics_app.py: key -> st.Page

EXTRA_CSS = """
<style>
.stat-card {border:1px solid var(--line); border-radius:10px; padding:10px 14px; background:var(--card); min-height:86px;
  margin-bottom:10px;}
.stat-label {font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; color:var(--ink2); font-weight:600;}
.stat-value {font-size:1.4rem; font-weight:700; color:var(--ink); line-height:1.2; display:flex; align-items:center; gap:8px;}
.stat-sub {font-size:.78rem; color:var(--ink2); margin-top:2px;}
.mini-card {border:1px solid var(--line); border-radius:10px; padding:10px 12px; background:var(--card); margin-bottom:10px;}
.mini-title {font-weight:700; font-size:.95rem; margin-bottom:6px; color:var(--ink);}
.mini-line {font-size:.84rem; line-height:1.6; color:var(--ink); display:flex; align-items:center; gap:6px;}
.mini-line b {margin-left:auto; font-variant-numeric:tabular-nums;}
.mini-line .m {color:var(--ink2); font-size:.76rem;}
.nav-card {border:1px solid var(--line); border-radius:10px; padding:11px 13px; background:var(--card); min-height:96px;
  margin-bottom:6px;}
.nav-q {font-weight:700; font-size:.95rem; margin-bottom:4px; color:var(--ink);}
.nav-b {font-size:.82rem; color:var(--ink2);}
.sec-note {font-size:.85rem; color:var(--ink2); margin:-6px 0 10px;}
.sb {display:flex; align-items:center; justify-content:space-between; gap:18px; border:1px solid var(--line);
  border-radius:12px; padding:14px 22px; background:var(--card); margin-bottom:14px;}
.sb .tm {flex:1; display:flex; align-items:center; gap:14px;} .sb .tm.h {justify-content:flex-end; text-align:right;}
.sb .nm {font-size:1.08rem; font-weight:700; color:var(--ink); text-wrap:balance;}
.sb {container-type:inline-size;}
@container (max-width: 700px) {.sb .nm {font-size:.9rem;} .sb .sc {font-size:1.7rem;} .sb .mid {min-width:96px; font-size:.72rem;}
  .sb .tm img, .sb .tm > span[title] {width:38px !important; height:38px !important; flex-basis:38px !important;}} .sb .rec {font-size:.8rem; color:var(--ink2);}
.sb .sc {font-size:2.3rem; font-weight:800; color:var(--ink); line-height:1; min-width:46px; text-align:center;}
.sb .sc.l {color:var(--ink2); font-weight:600;}
.sb .mid {text-align:center; color:var(--ink2); font-size:.82rem; min-width:150px;}
.thdr {display:flex; align-items:center; gap:18px; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:14px;}
.thdr .who {flex:1;} .thdr .kicker {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:var(--acc); font-weight:650;}
.thdr .ttl {font-size:1.8rem; font-weight:700; color:var(--ink); line-height:1.15;} .thdr .sub {font-size:.9rem; color:var(--ink2);}
</style>
"""


def init_page(title: str, sub: str = "", kicker: str = ""):
    ui.setup()
    st.markdown(EXTRA_CSS, unsafe_allow_html=True)
    _sidebar_top()
    if title:
        ui.header(title, sub=sub, kicker=kicker, meta=fresh())


def fresh() -> str:
    b = D.meta().get("built")
    if not b:
        return ""
    import datetime as dt
    t = pd.Timestamp(b)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return ui.fresh(t.tz_convert(dt.datetime.now().astimezone().tzinfo).tz_localize(None).isoformat())


DEFAULT_PROJECTIONS_URL = "https://nll-projections.streamlit.app"


def projections_url() -> str:
    """Projections app URL: secret `projections_url`, else env var, else the public app."""
    try:
        v = st.secrets.get("projections_url")
        if v:
            return str(v)
    except Exception:  # noqa: BLE001  (no secrets file)
        pass
    return os.environ.get("projections_url") or os.environ.get("PROJECTIONS_URL") or DEFAULT_PROJECTIONS_URL


def _sidebar_top():
    """Sidebar: link to the Projections app, a Filters block the pickers fill, the current selection, data note."""
    m = D.meta()
    with st.sidebar:
        st.page_link(projections_url(), label="NLL Projections app", icon=":material/open_in_new:",
                     help="Game and player projections, in a separate app")
        st.session_state["_sb_filters"] = st.container()
        st.session_state["_sb_filters_hdr"] = False
        st.session_state["_sb_sel"] = st.empty()
        _render_selection()
        st.button("Clear selection", key="sb_clear", on_click=clear_selection, width="stretch",
                  help="Forget the player, team and game carried between pages (season and games filters stay)")
        st.caption(f"nllstats.com snapshot {m.get('nllstats_stamp', '?')} · official nll.com box scores for recent "
                   "games · stats only, no projections")


def _filters():
    """The sidebar Filters container for this run (falls back to the sidebar itself)."""
    c = st.session_state.get("_sb_filters")
    if c is None:
        return st.sidebar
    if not st.session_state.get("_sb_filters_hdr"):
        c.markdown("**Filters**")
        st.session_state["_sb_filters_hdr"] = True
    return c


def _render_selection():
    ph = st.session_state.get("_sb_sel")
    if ph is None:
        return
    bits = []
    s = st.session_state.get("sel_season")
    if s is not None:
        try:
            bits.append(f"Season: {D.season_label(int(s))}")
        except (TypeError, ValueError):
            pass
    if st.session_state.get("sel_po") is not None:
        bits.append("Games: " + ("Playoffs" if st.session_state["sel_po"] else "Regular season"))
    t = st.session_state.get("sel_team")
    if t:
        bits.append(f"Team: {TEAM_NAME.get(t, t)}")
    p = st.session_state.get("sel_player")
    if p is not None:
        bits.append(f"Player: {D.name_of(p)}")
    g = st.session_state.get("sel_game")
    if g is not None:
        bits.append(f"Game: {_game_label(g)}")
    with ph.container():
        st.caption("**Current selection**" + ("".join(f"  \n{escape(b)}" for b in bits) if bits else "  \nnone yet"))


def _game_label(gid) -> str:
    try:
        g = D.games().set_index("game_id").loc[int(gid)]
        return f"{g.away} at {g.home}, {g.date:%b %d %Y}"
    except Exception:  # noqa: BLE001
        return str(gid)


SEL_WIDGETS = "_sel_widgets"      # widget keys that hold a player/team/game choice, wiped by Clear selection


def _register(key: str):
    st.session_state.setdefault(SEL_WIDGETS, set()).add(key)


def clear_selection():
    for k in ("sel_player", "sel_team", "sel_game"):
        st.session_state.pop(k, None)
    for k in list(st.session_state.get(SEL_WIDGETS, set())):
        st.session_state.pop(k, None)
    st.session_state[SEL_WIDGETS] = set()
    for k in ("player", "team", "game"):
        _qp(k, None)


def section(title: str, note: str = ""):
    st.markdown(f"#### {title}")
    if note:
        st.markdown(f"<div class='sec-note'>{escape(note)}</div>", unsafe_allow_html=True)


def stat_card(label: str, value: str, sub: str | None = None, team: str | None = None, html_value: bool = False):
    v = value if html_value else escape(str(value))
    lg = logo(team, 26) if team else ""
    st.markdown(f"<div class='stat-card'><div class='stat-label'>{escape(label)}</div>"
                f"<div class='stat-value'>{lg}{v}</div>"
                f"{f'<div class=stat-sub>{escape(str(sub))}</div>' if sub else ''}</div>", unsafe_allow_html=True)


def nav_card(q: str, body: str):
    st.markdown(f"<div class='nav-card'><div class='nav-q'>{escape(q)}</div><div class='nav-b'>{escape(body)}</div></div>",
                unsafe_allow_html=True)


def team_header(team: str, sub: str = "", kicker: str = "Team"):
    st.markdown(f"<div class='thdr'>{logo(team, 72, title=False)}<div class='who'><div class='kicker'>{escape(kicker)}</div>"
                f"<div class='ttl'>{escape(TEAM_NAME.get(team, team))}</div><div class='sub'>{escape(sub)}</div></div></div>",
                unsafe_allow_html=True)


def scoreboard(away: str, ag, home: str, hg, mid: str = "", away_sub: str = "", home_sub: str = ""):
    aw, hw = (ag > hg), (hg > ag)
    st.markdown(
        f"<div class='sb'><div class='tm'>{logo(away, 56, False)}<div><div class='nm'>{escape(TEAM_NAME.get(away, away))}</div>"
        f"<div class='rec'>{escape(away_sub)}</div></div><div class='sc{'' if aw else ' l'}' style='margin-left:auto'>{int(ag)}</div></div>"
        f"<div class='mid'>{mid}</div>"
        f"<div class='tm h'><div class='sc{'' if hw else ' l'}' style='margin-right:auto'>{int(hg)}</div><div><div class='nm'>"
        f"{escape(TEAM_NAME.get(home, home))}</div><div class='rec'>{escape(home_sub)}</div></div>{logo(home, 56, False)}</div></div>",
        unsafe_allow_html=True)


def leader_card(title: str, rows: list[tuple[str, str, str]]):
    """rows: (team, name, value)."""
    lines = "".join(f"<div class='mini-line'>{i + 1}. {logo(t, 16)} {escape(n)} <b>{escape(v)}</b></div>"
                    for i, (t, n, v) in enumerate(rows))
    st.markdown(f"<div class='mini-card'><div class='mini-title'>{escape(title)}</div>{lines}</div>", unsafe_allow_html=True)


# ---- selection shared between pages (session state + query params) --------------------------------------
def _qp(key, value):
    try:
        if value is None:
            st.query_params.pop(key, None)
        else:
            st.query_params[key] = str(value)
    except Exception:
        pass


def select(kind: str, value):
    changed = st.session_state.get(f"sel_{kind}") != value
    st.session_state[f"sel_{kind}"] = value
    if changed:
        _render_selection()


def selected(kind: str, default=None):
    v = st.session_state.get(f"sel_{kind}")
    if v is None:
        v = st.query_params.get(kind)
    return v if v is not None else default


def link_to(page_key: str, label: str, **sel):
    """Page link that carries a selection (player=, team=, game=) to the target page."""
    for k, v in sel.items():
        if v is not None:
            st.session_state[f"sel_{k}"] = v
    if page_key in PAGES:
        st.page_link(PAGES[page_key], label=label, icon=":material/arrow_forward:")


def index_of(options, value, fallback: int = 0) -> int:
    try:
        return list(options).index(value)
    except ValueError:
        return fallback


def season_picker(label="Season", key="season", options=None, container=None):
    """Season filter. Lives in the sidebar by default and is remembered across pages."""
    opts = options or D.seasons()
    cur = selected("season")
    try:
        cur = int(cur) if cur is not None else None
    except ValueError:
        cur = None
    s = (container or _filters()).selectbox(label, opts, index=index_of(opts, cur), format_func=D.season_label, key=key)
    select("season", s)
    return s


def team_picker(season: int | None = None, label="Team", key="team", container=None, teams=None):
    """Team filter (sidebar by default); the choice carries to every page that shows one team."""
    opts = teams or (D.teams_in(season) if season else sorted(TEAM_NAME, key=lambda t: TEAM_NAME[t]))
    t = (container or _filters()).selectbox(label, opts, index=index_of(opts, selected("team")),
                                            format_func=lambda x: TEAM_NAME.get(x, x), key=key)
    _register(key)
    select("team", t)
    return t


def scope_picker(key="scope", container=None) -> bool:
    """Regular season (False) or playoffs (True); sidebar by default, remembered across pages."""
    dflt = "Playoffs" if st.session_state.get("sel_po") else "Regular season"
    v = (container or _filters()).segmented_control("Games", ["Regular season", "Playoffs"], default=dflt, key=key)
    po = v == "Playoffs"
    select("po", po)
    return po


def window_picker(key: str, options=None, container=None, label="Time frame") -> str:
    """Season / Career / Last 5 / Last 10 (games of the chosen season)."""
    opts = options or D.SCOPES
    v = (container or st).segmented_control(label, opts, default=opts[0], key=key,
                                            help="Last 5 / Last 10 = each player's or team's last games of the season chosen")
    return v or opts[0]


def download(df: pd.DataFrame, name: str, key: str | None = None, container=None):
    """Small 'Download CSV' button for a table (logo and hidden helper columns dropped)."""
    if df is None or len(df) == 0:
        return
    out = df.drop(columns=[c for c in df.columns if str(c).strip() == "" or str(c).startswith("_")], errors="ignore")
    fn = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.lower()).strip("_") or "table"
    (container or st).download_button("Download CSV", out.to_csv(index=False).encode("utf-8"), file_name=f"nll_{fn}.csv",
                                      mime="text/csv", key=key or f"dl_{fn}", icon=":material/download:", on_click="ignore",
                                      type="tertiary")


LOGO_CFG = st.column_config.ImageColumn(" ", width=40)
PCT = st.column_config.NumberColumn(format="percent")


def table(df: pd.DataFrame, cfg: dict | None = None, height: int | None = None, logo_team: str | None = None,
          csv: str | None = None, **kw):
    """st.dataframe with an optional team-logo column first; csv=name adds a Download CSV button under it."""
    cfg = dict(cfg or {})
    df = df.copy()
    for c, v in cfg.items():      # percent columns: one decimal (82.1%, not 82.13%)
        if v is PCT and c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    if logo_team and logo_team in df:
        df = D.logo_col(df, logo_team)
        cfg[" "] = LOGO_CFG
    h = height if height is not None else min(620, ui.fit_height(len(df)))
    ev = st.dataframe(df, hide_index=True, width="stretch", height=h, column_config=cfg, **kw)
    if csv:
        download(df, csv)
    return ev
