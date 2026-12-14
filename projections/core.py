"""Shared app state for the NLL projections app: data, cached contexts and projections, overrides, formatting,
pickers and the game board. Pages are in projections_app.py (repo root)."""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "projections"))
import ui  # noqa: E402
from nll import model as M  # noqa: E402
from nll import project as PJ  # noqa: E402
from nll import store  # noqa: E402
from nll.paths import CURRENT_SEASON, LAKE  # noqa: E402

PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"
N_SIMS = 10000
from nll.brand import COLOR, LOGO, LEAGUE_LOGO, TEAM_NAME, logo, team_chip  # noqa: E402,F401
SHORT_NAME = {k: v.split()[-1] if k not in ("LV", "PCL", "NY", "NE") else {"LV": "Desert Dogs", "PCL": "Panther City",
              "NY": "Riptide", "NE": "Black Wolves"}[k] for k, v in TEAM_NAME.items()}
POS_ORDER = {"F": 0, "T": 1, "D": 2, "G": 3}
LONG_POS = {"F": "Forward", "T": "Transition", "D": "Defence", "G": "Goalie"}
POS_HELP = "F forward · T transition · D defence · G goalie"
SHORT = {"pts": "PTS", "g": "G", "a": "A", "sog": "SOG", "lb": "LB", "cto": "CTO", "to": "TO", "pim": "PIM",
         "fow": "FOW", "sv": "SV", "ga": "GA"}
LONG = {"pts": "Points", "g": "Goals", "a": "Assists", "sog": "Shots on goal", "lb": "Loose balls",
        "cto": "Caused turnovers", "to": "Turnovers", "pim": "Penalty minutes", "fow": "Faceoff wins", "sv": "Saves",
        "ga": "Goals allowed"}
LINEUP_SOURCE = {"override": "Your lineup", "last game": "Last game, updated for roster and injury report",
                 "actual": "Players who dressed"}
# prop columns "oX.5 STAT" -> (stat, k) = P(stat >= k)
PROPS = {f"o{k - 0.5:g} {SHORT[s]}": (s, k) for s, ks in {
    "pts": (2, 3, 4, 5, 6, 7, 8), "g": (1, 2, 3, 4), "a": (1, 2, 3, 4, 5), "sog": (3, 4, 5, 6, 7, 8, 10),
    "lb": (3, 4, 5, 6, 7), "cto": (1, 2), "fow": (5, 7, 9, 11, 13, 15)}.items() for k in ks}
VIEWS = {
    "Overview": ["PTS", "G", "A", "SOG", "LB", "o2.5 PTS", "o4.5 PTS", "o0.5 G", "o1.5 G", "o1.5 A", "o4.5 SOG"],
    "Scoring": ["PTS", "G", "A", "o1.5 PTS", "o2.5 PTS", "o3.5 PTS", "o4.5 PTS", "o5.5 PTS", "o6.5 PTS", "o0.5 G", "o1.5 G",
                "o2.5 G", "o3.5 G", "o0.5 A", "o1.5 A", "o2.5 A", "o3.5 A"],
    "Shooting": ["G", "SOG", "Sh%", "o2.5 SOG", "o3.5 SOG", "o4.5 SOG", "o5.5 SOG", "o6.5 SOG", "o7.5 SOG", "o9.5 SOG"],
    "Defence & possession": ["LB", "CTO", "TO", "PIM", "o2.5 LB", "o3.5 LB", "o4.5 LB", "o5.5 LB", "o6.5 LB", "o0.5 CTO",
                             "o1.5 CTO"],
    "Faceoffs": ["FOW", "Draws", "FO%", "o4.5 FOW", "o6.5 FOW", "o8.5 FOW", "o10.5 FOW", "o12.5 FOW", "o14.5 FOW"],
}
ID_COLS = ["Team", "Pos", "Player"]


def setup():
    ui.setup()
    try:
        st.logo(LEAGUE_LOGO, size="large", link="https://www.nll.com")
    except Exception:  # noqa: BLE001
        pass


LOGO_COL = st.column_config.ImageColumn("", width=36, help="Team", pinned=True)


def matchup_banner(away: str, home: str, pr: dict, row=None) -> str:
    """Logo-vs-logo strip above the game board: logos, names, projected (or final) score."""
    fin = row is not None and bool(getattr(row, "final", False))
    sa = f"{int(row.ag)}" if fin else f"{pr['mu_a']:.1f}"
    sh = f"{int(row.hg)}" if fin else f"{pr['mu_h']:.1f}"
    lab = "Final" if fin else "Projected"

    def side(t, sc, right):
        nm = f"<div class='mbn'>{esc(team_name(t))}</div>"
        return (f"<div class='mbs{' r' if right else ''}'>{'' if right else logo(t, 54)}<div>{nm}</div>"
                f"<div class='mbsc'>{sc}</div>{logo(t, 54) if right else ''}</div>")
    return (f"<div class='mb'>{side(away, sa, False)}<div class='mbv'>{lab}<br>@</div>{side(home, sh, True)}</div>")


def esc(x) -> str:
    return html.escape(str(x))


def team_name(t) -> str:
    return TEAM_NAME.get(t, t)


# ---------------------------------------------------------------- data + caching
def _code_version() -> str:
    h = hashlib.md5()
    for f in [ROOT / "projections_app.py", *sorted((ROOT / "projections").glob("*.py")), *sorted((ROOT / "nll").glob("*.py"))]:
        try:
            h.update(f.read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:8]


_CODE = _code_version()


def ver() -> str:
    p = LAKE / "meta.parquet"
    return f"{p.stat().st_mtime if p.exists() else 0}-{_CODE}"


@st.cache_resource(max_entries=1, show_spinner=False)
def _tables(v: str):
    T = PJ.load()
    T["games"]["date"] = pd.to_datetime(T["games"].date)
    return T


def tables():
    return _tables(ver())


@st.cache_data(show_spinner=False)
def _lake(name: str, v: str) -> pd.DataFrame:
    p = LAKE / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def lake(name: str) -> pd.DataFrame:
    return _lake(name, ver())


def meta() -> dict:
    m = lake("meta")
    return m.iloc[0].to_dict() if len(m) else {}


def fresh() -> str:
    b = meta().get("built")
    if not b:
        return ""
    t = pd.Timestamp(b)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return ui.fresh(t.tz_convert(dt.datetime.now().astimezone().tzinfo).tz_localize(None).isoformat())


@st.cache_resource(max_entries=6, show_spinner="Loading ratings for this date…")
def _ctx(date: str, v: str):
    return PJ.Context(_tables(v), date), threading.Lock()


def ctx(date: str):
    return _ctx(str(date)[:10], ver())[0]


# ---------------------------------------------------------------- overrides (shared store + session copy)
def overrides() -> dict:
    if "ov" not in st.session_state:
        try:
            st.session_state.ov = store.load()
        except Exception as e:  # noqa: BLE001
            st.session_state.ov = {}
            st.session_state.ov_err = str(e)
    return st.session_state.ov


def save_overrides(ov: dict, msg: str = "Saved"):
    ov = store.clean(ov)
    st.session_state.ov = ov
    try:
        store.save(ov)
        st.toast(msg, icon=":material/check:")
    except Exception as e:  # noqa: BLE001
        st.toast(f"Couldn't save to the shared store ({e}); kept for this session.", icon=":material/warning:")


def ov_key() -> str:
    return json.dumps(store.clean(overrides()), sort_keys=True)


def n_overrides() -> int:
    return store.count(overrides())


# ---------------------------------------------------------------- schedule / games
@st.cache_data(show_spinner=False)
def _schedule(v: str) -> pd.DataFrame:
    T = _tables(v)
    s = T["schedule"].copy()
    s["date"] = pd.to_datetime(s.date)
    g = T["games"].dropna(subset=["nll_id"])[["nll_id", "game_id"]].copy()
    g["nll_id"] = g.nll_id.astype("int64")
    s = s.merge(g, on="nll_id", how="left")
    s["final"] = s.status.eq("COMP")
    s["start"] = pd.to_datetime(s.start_utc, utc=True, errors="coerce")
    return s.sort_values(["date", "start"]).reset_index(drop=True)


def schedule() -> pd.DataFrame:
    return _schedule(ver())


def season_dates() -> list[str]:
    s = schedule()
    today = pd.Timestamp(dt.date.today())
    up = sorted({str(d)[:10] for d in s[(~s.final) & (s.date >= today)].date})
    past = sorted({str(d)[:10] for d in s[(s.date < today) | s.final].date}, reverse=True)
    return up + [d for d in past if d not in up]


def fmt_day(d: str) -> str:
    s = schedule()
    x = s[s.date == pd.Timestamp(d)]
    done = len(x) and x.final.all()
    po = len(x) and (x.phase == "PO").any()
    return f"{pd.Timestamp(d):%a %b %d, %Y}".replace(" 0", " ") + (" · playoffs" if po else "") + (" · final" if done else "")


def pick_day(key: str = "day") -> str:
    days = season_dates()
    if not days:
        st.warning("No schedule yet.")
        st.stop()
    if key not in st.session_state or st.session_state[key] not in days:
        st.session_state[key] = days[0]
    return st.sidebar.selectbox("Date", days, format_func=fmt_day, key=key)


CUSTOM = -1


def pick_game(day: str):
    """Returns (schedule row or None, home, away, neutral)."""
    g = schedule()
    g = g[g.date == pd.Timestamp(day)]
    label = {int(r.nll_id): f"{r.away} @ {r.home}" + (f" · final {int(r.ag)}-{int(r.hg)}" if r.final else "")
             for r in g.itertuples()}
    label[CUSTOM] = "Custom matchup…"
    k = f"game_{day}"
    if k in st.session_state and st.session_state[k] not in label:
        del st.session_state[k]
    gid = st.sidebar.selectbox("Game", list(label), format_func=label.get, key=k)
    if gid == CUSTOM:
        teams = sorted(tables()["rosters"].team.dropna().unique())
        away = st.sidebar.selectbox("Away", teams, index=0, format_func=team_name, key="c_away")
        home = st.sidebar.selectbox("Home", [t for t in teams if t != away], format_func=team_name, key="c_home")
        neutral = st.sidebar.toggle("Neutral site", value=False, key="c_neutral")
        return None, home, away, neutral
    r = g[g.nll_id == gid].iloc[0]
    return r, r.home, r.away, False


def day_kicker(day: str) -> str:
    if day == str(dt.date.today()):
        return "Today"
    s = schedule()
    x = s[s.date == pd.Timestamp(day)]
    if len(x) and x.final.all():
        return "Final"
    return "Upcoming" if day > str(dt.date.today()) else "Past date"


# ---------------------------------------------------------------- projections
def use_actual_mode() -> bool:
    return st.session_state.get("past_lineups", "Players who dressed") == "Players who dressed"


@st.cache_data(max_entries=96, show_spinner="Simulating the game…")
def _project(date: str, home: str, away: str, game_id, use_actual: bool, neutral: bool, ovk: str, v: str,
             n_sims: int = N_SIMS) -> dict:
    c, lock = _ctx(date, v)
    with lock:
        return c.game(home, away, json.loads(ovk), n_sims=n_sims, game_id=game_id, use_actual=use_actual,
                      neutral=neutral)


def project(day: str, row, home: str, away: str, neutral: bool = False, n_sims: int = N_SIMS) -> dict:
    gid = None
    final = False
    if row is not None:
        gid = int(row.game_id) if pd.notna(row.game_id) else None
        final = bool(row.final)
    return _project(str(day)[:10], home, away, gid, final and use_actual_mode() and gid is not None, neutral,
                    ov_key(), ver(), n_sims)


@st.cache_data(max_entries=6, show_spinner="Simulating the game (keeping every simulation for parlays)…")
def _project_draws(date: str, home: str, away: str, game_id, use_actual: bool, neutral: bool, ovk: str, v: str,
                   n_sims: int = N_SIMS) -> dict:
    c, lock = _ctx(date, v)
    with lock:
        return c.game(home, away, json.loads(ovk), n_sims=n_sims, game_id=game_id, use_actual=use_actual,
                      neutral=neutral, keep_draws=True)


def project_draws(day: str, row, home: str, away: str, neutral: bool = False) -> dict:
    """Same projection as project() (same seed and inputs, so identical numbers) plus every simulation."""
    gid = None
    final = False
    if row is not None:
        gid = int(row.game_id) if pd.notna(row.game_id) else None
        final = bool(row.final)
    return _project_draws(str(day)[:10], home, away, gid, final and use_actual_mode() and gid is not None, neutral,
                          ov_key(), ver())


def day_projections(day: str) -> list[tuple]:
    g = schedule()
    g = g[g.date == pd.Timestamp(day)]
    return [(r, project(day, r, r.home, r.away)) for r in g.itertuples()]


# ---------------------------------------------------------------- formatting
def american(p) -> str:
    if p is None or not np.isfinite(p) or p <= 0 or p >= 1:
        return "—"
    p = min(max(p, 0.005), 0.995)
    return f"{-100 * p / (1 - p):+.0f}" if p > 0.5 else (f"+{100 * (1 - p) / p:.0f}" if p < 0.5 else "+100")


def odds_mode() -> bool:
    return st.session_state.get("prob_view", "Percent") == "True odds"


def odds_toggle():
    st.sidebar.segmented_control("Show chances as", ["Percent", "True odds"], default="Percent", key="prob_view",
                                 help="True odds = the American price with no bookmaker margin, implied by the model's "
                                      "probability (50% = +100, 60% = -150).")


def past_toggle():
    st.sidebar.segmented_control("Finished games use", ["Players who dressed", "Projected lineup"],
                                 default="Players who dressed", key="past_lineups",
                                 help="For games already played: project with the lineup that actually dressed (a fair "
                                      "test of the model's numbers), or with the lineup the model would have projected "
                                      "that morning.")


def ge(lad, k: int) -> float:
    if isinstance(lad, str):
        lad = json.loads(lad)
    return float(lad[k - 1]) if isinstance(lad, (list, tuple, np.ndarray)) and 0 < k <= len(lad) else 0.0


def pct_cols(t: pd.DataFrame, cols: list[str]):
    t = t.copy()
    if odds_mode():
        for c in cols:
            t[c] = t[c].map(american)
        return t, {c: st.column_config.TextColumn(c, width=70) for c in cols}
    for c in cols:
        t[c] = (t[c] * 100).round()
    return t, {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=78) for c in cols}


def player_table(p: pd.DataFrame) -> pd.DataFrame:
    q = p[p.Pos != "G"].copy()
    q["_o"] = q.Pos.map(POS_ORDER).fillna(9)
    q = q.sort_values(["Team", "_o", "pts"], ascending=[True, True, False])
    out = q[["Team", "Pos", "Player", "player"]].copy()
    for s, lab in SHORT.items():
        if s in q and s not in ("sv", "ga"):
            out[lab] = q[s]
    out["Sh%"] = q.g / q.sog.clip(lower=1e-6) * 100
    if "foa" in q:
        taker = q.fow_lad.map(lambda x: isinstance(x, (list, str, np.ndarray))) if "fow_lad" in q else q.foa > 0
        out["Draws"] = q.foa.where(taker)
        out["FO%"] = (q.fo_pct * 100).where(taker)
        out["FOW"] = q.fow.where(taker)
    for h, (s, k) in PROPS.items():
        out[h] = [ge(x, k) if x is not None and not (isinstance(x, float) and np.isnan(x)) else np.nan
                  for x in q[f"{s}_lad"]] if f"{s}_lad" in q else np.nan
    return out.reset_index(drop=True)


def show(t: pd.DataFrame, view: str | None = None, height="auto", key=None):
    t = t.copy()
    if view == "Faceoffs" and "Draws" in t:
        t = t[t.Draws.notna()].sort_values("FOW", ascending=False)
    if view:
        t = t[[c for c in ID_COLS if c in t] + [c for c in VIEWS[view] if c in t]]
    else:
        t = t.drop(columns=["player"], errors="ignore")
    pcols = [c for c in t.columns if c in PROPS]
    t, cfg = pct_cols(t, pcols)
    for c in pcols:
        s_, k_ = PROPS[c]
        cfg[c]["help"] = f"True probability of the over on {k_ - 0.5:g} {LONG[s_].lower()}"
    cfg |= {c: st.column_config.NumberColumn(c, format="%.2f", width="small") for c in SHORT.values() if c in t}
    cfg["Sh%"] = st.column_config.NumberColumn("Sh%", format="%.1f", width="small", help="Projected shooting %")
    cfg["Draws"] = st.column_config.NumberColumn("Draws", format="%.1f", width="small", help="Projected faceoffs taken")
    cfg["FO%"] = st.column_config.NumberColumn("FO%", format="%.1f", width="small",
                                               help="Projected faceoff win % tonight (his FO% vs the opposing taker)")
    cfg["Team"] = st.column_config.TextColumn("Team", width=50, pinned=True)
    cfg["Pos"] = st.column_config.TextColumn("Pos", width=44, pinned=True, help=POS_HELP)
    cfg["Player"] = st.column_config.TextColumn("Player", width=170, pinned=True)
    if "Team" in t:
        t.insert(0, " ", t.Team.map(LOGO))
        cfg[" "] = st.column_config.ImageColumn(" ", width=32, pinned=True)
    st.dataframe(t, hide_index=True, column_config=cfg, width="stretch", height=height, key=key)


def view_picker(key: str) -> str:
    return st.segmented_control("View", list(VIEWS), default="Overview", key=key,
                                help="Which stats to show. oX.5 = true probability of the over. Faceoffs: the "
                                     "dressed faceoff takers only.") or "Overview"


# ---------------------------------------------------------------- game board (sportsbook card)
BOARD_CSS = """<style>
.gb{font-family:"Source Sans Pro","Segoe UI",sans-serif;border:1px solid var(--line);border-radius:10px;
    padding:10px 12px 8px;background:var(--card);color:var(--ink)}
.gb .bar{display:flex;height:6px;border-radius:3px;overflow:hidden;margin:2px 0 4px}
.gb .bar span{display:block}
.gb .barlab{display:flex;justify-content:space-between;font-size:11px;color:var(--ink2);margin-bottom:6px}
.gb table{width:100%;border-collapse:separate;border-spacing:4px 4px}
.gb th{font-size:11px;font-weight:600;color:var(--ink2);text-align:center;padding:0 4px;text-transform:uppercase;letter-spacing:.03em}
.gb td{text-align:center;border-radius:7px;padding:4px 6px;background:var(--cell);line-height:1.15}
.gb td.t{text-align:left;background:none;padding-left:0;white-space:nowrap}
.gb td.fav{background:var(--tint)}
.gb .o{font-weight:700;font-size:15px}.gb .p{font-size:11px;color:var(--ink2)}
.gb .tm{font-weight:700;font-size:15px}.gb .xg{font-size:11px;color:var(--ink2)}
.mb{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:14px;margin:4px 0 12px;
 padding:12px 18px;border:1px solid var(--line);border-radius:12px;background:var(--card)}
.mbs{display:flex;align-items:center;gap:12px}.mbs.r{justify-content:flex-end;text-align:right}
.mbn{font-weight:700;font-size:1.05rem}.mbsc{font-size:1.9rem;font-weight:800;margin:0 8px;font-variant-numeric:tabular-nums}
.mbv{color:var(--muted);font-size:.75rem;text-align:center;text-transform:uppercase;letter-spacing:.06em}
.mb{container-type:inline-size}.mbs{min-width:0}.mbs>div:not(.mbsc){min-width:0}
@container (max-width:620px){.mb .mbs img,.mb .mbs span[title]{width:34px!important;height:34px!important;flex-basis:34px!important}
 .mbn{font-size:.85rem}.mbsc{font-size:1.4rem;margin:0 4px}.mb{gap:8px;padding:10px 12px}.mbs{gap:7px}}
.gb td.t img,.gb td.t span[title]{margin-right:6px}
.gb .dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:middle}
.gb.sm{padding:8px 9px 6px}.gb.sm .o,.gb.sm .tm{font-size:13px}.gb.sm td{padding:3px 4px}
.gb .ttl{font-size:12px;font-weight:600;color:var(--ink2);margin-bottom:2px;display:flex;justify-content:space-between}
.gb .fin{color:var(--ink);font-weight:700}
.gb .gk{font-size:11px;color:var(--ink2);margin-top:2px}
</style>"""


def _cell(label: str, p: float) -> str:
    return (f"<td class='{'fav' if p >= 0.5 else ''}'><div class='o'>{label}{' ' if label else ''}{american(p)}</div>"
            f"<div class='p'>{p:.0%}</div></td>")


def board_html(pr: dict, small: bool = False, title: str = "", right: str = "") -> str:
    mk = pr["markets"]
    ph, pa = mk["p_home"], 1 - mk["p_home"]
    rows = ""
    lu = pr.get("lineups", {})
    for side, team, mu, pw in (("away", pr["away"], pr["mu_a"], pa), ("home", pr["home"], pr["mu_h"], ph)):
        fav = (side == "home") == mk["fav_home"]
        spr = _cell(f"-{mk['spread']:g}", mk["p_fav_cover"]) if fav else _cell(f"+{mk['spread']:g}", 1 - mk["p_fav_cover"])
        tot = _cell(f"o{mk['total']:g}", mk["p_over"]) if side == "away" else _cell(f"u{mk['total']:g}", 1 - mk["p_over"])
        gk = lu.get(team, {}).get("goalie_name")
        rows += (f"<tr><td class='t'>{logo(team, 26 if not small else 20)} "
                 f"<span class='tm'>{esc(team_name(team))}</span> <span class='xg'>{mu:.1f} proj</span>"
                 f"{f'<div class=gk>G {esc(gk)}</div>' if gk and not small else ''}</td>{_cell('', pw)}{spr}{tot}</tr>")
    bar = (f"<div class='bar'><span style='width:{pa:.1%};background:{COLOR.get(pr['away'], ACT)}'></span>"
           f"<span style='width:{ph:.1%};background:{COLOR.get(pr['home'], PROJ)}'></span></div>"
           f"<div class='barlab'><span>{pr['away']} {pa:.0%}</span><span>win probability · OT {mk.get('p_ot', 0):.0%}</span>"
           f"<span>{ph:.0%} {pr['home']}</span></div>")
    ttl = f"<div class='ttl'><span>{esc(title)}</span><span class='fin'>{right}</span></div>" if title or right else ""
    return (f"<div class='gb{' sm' if small else ''}'>{ttl}{bar}<table><tr><th></th><th>Moneyline</th><th>Spread</th>"
            f"<th>Total</th></tr>{rows}</table></div>")


def alt_lines(pr: dict):
    mk = pr["markets"]
    fav, dog = (pr["home"], pr["away"]) if mk["fav_home"] else (pr["away"], pr["home"])
    c1, c2, c3 = ui.flow(3, 300, key="altlines")
    t = pd.DataFrame([{"Total": f"{k:g}", "Over": p, "Under": 1 - p} for k, p in mk["alt_tot"].items() if k > 0])
    s = pd.DataFrame([{"Spread": f"{fav} -{k:g} / {dog} +{k:g}", f"{fav} covers": p, f"{dog} covers": 1 - p}
                      for k, p in mk["alt_spr"].items()])
    from scipy.stats import poisson
    tt = []
    for team, mu in ((pr["away"], pr["mu_a"]), (pr["home"], pr["mu_h"])):
        for L in np.arange(np.floor(mu) - 2.5, np.floor(mu) + 3.5, 1.0):
            tt.append({"Team total": f"{team} o{L:g}", "Over": float(poisson.sf(np.floor(L), mu)),
                       "Under": float(poisson.cdf(np.floor(L), mu))})
    for col, df in ((c1, t), (c2, s), (c3, pd.DataFrame(tt))):
        df, cfg = pct_cols(df, list(df.columns[1:]))
        col.dataframe(df, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Full-game lines (overtime counts). Team totals are regulation goals.")


def analytics_url() -> str:
    import os
    try:
        v = st.secrets.get("analytics_url")
    except Exception:  # noqa: BLE001 - no secrets file locally
        v = None
    return v or os.environ.get("ANALYTICS_URL") or os.environ.get("analytics_url") or "https://nll-analytics.streamlit.app"


def sidebar_status():
    st.sidebar.page_link(analytics_url(), label="NLL Analytics app", icon=":material/open_in_new:",
                         help="Stats only: league, teams, players, GAR ratings (opens the companion app)")
    n = n_overrides()
    where = "shared gist" if store.backend() == "gist" else "this computer"
    st.sidebar.caption(f"{'🎛️ ' + str(n) + ' override' + ('s' if n != 1 else '') + ' active · ' if n else ''}"
                       f"saved to {where}")
