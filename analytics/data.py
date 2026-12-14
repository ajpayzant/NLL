"""Cached loaders and derived tables for the Analytics app. Everything comes from data/lake (built by nll.lake)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nll.brand import COLOR, LOGO, TEAM_NAME  # noqa: E402,F401
from nll.paths import CURRENT_SEASON, LAKE  # noqa: E402

POS_NAME = {"F": "Forward", "T": "Transition", "D": "Defence", "G": "Goalie"}
POS_ORDER = {"F": 0, "T": 1, "D": 2, "G": 3}
FIRST_SEASON = 2006          # player shots usable from 2006


def season_label(s: int) -> str:
    return f"{int(s) - 1}-{str(int(s))[2:]}"


def _ver() -> str:
    p = LAKE / "meta.parquet"
    return str(p.stat().st_mtime) if p.exists() else "0"


@st.cache_data(show_spinner="Loading data…")
def _load(name: str, v: str) -> pd.DataFrame:
    p = LAKE / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def lake(name: str) -> pd.DataFrame:
    return _load(name, _ver())


def meta() -> dict:
    m = lake("meta")
    return m.iloc[0].to_dict() if len(m) else {}


def games() -> pd.DataFrame:
    g = lake("games").copy()
    g["date"] = pd.to_datetime(g.date)
    return g[g.season >= FIRST_SEASON]


@st.cache_data(show_spinner=False)
def _players(v: str) -> pd.DataFrame:
    p = _load("players", v).copy()
    r = _load("rosters", v)
    if len(r):
        cur = r.dropna(subset=["player"]).drop_duplicates("player").set_index("player")
        p["photo"] = p.photo.fillna(p.player.map(cur.photo))
    return p.set_index("player")


def players() -> pd.DataFrame:
    return _players(_ver())


def names() -> pd.Series:
    return players()["name"]


def name_of(pid) -> str:
    try:
        return str(players().at[int(pid), "name"])
    except (KeyError, ValueError, TypeError):
        return str(pid)


@st.cache_data(show_spinner=False)
def _pg(v: str) -> pd.DataFrame:
    pg = _load("player_games", v)
    pg = pg[(pg.season >= FIRST_SEASON) & (pg.pos != "G")].copy()
    pg["fol"] = (pg.foa - pg.fow).clip(lower=0)
    return pg


def player_games() -> pd.DataFrame:
    """Runner game lines (forwards, transition, defence). Goalies are in goalie_games()."""
    return _pg(_ver())


@st.cache_data(show_spinner=False)
def _gg(v: str) -> pd.DataFrame:
    gg = _load("goalie_games", v)
    gg = gg[gg.season >= FIRST_SEASON].copy()
    gg["min"] = gg.sec / 60
    return gg


def goalie_games() -> pd.DataFrame:
    return _gg(_ver())


@st.cache_data(show_spinner=False)
def _team_games(v: str) -> pd.DataFrame:
    """One row per team per game with box totals and the opponent's, plus result."""
    g = _load("games", v).copy()
    g["date"] = pd.to_datetime(g.date)
    g = g[g.season >= FIRST_SEASON]
    pg = _pg(v)
    gg = _gg(v)
    box = pg.groupby(["game_id", "team"])[["sog", "lb", "to", "cto", "blk", "pim", "ppg", "shg", "fow", "foa", "a"]].sum()
    gbox = gg.groupby(["game_id", "team"])[["sf", "sv", "ga"]].sum()
    pen = _load("penalties", v)
    goals = _load("goals", v)
    pp = goals.groupby(["game_id", "team"]).agg(en=("en", "sum")) if len(goals) else None
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        x = g[["game_id", "season", "date", "playoffs", "round", "ot"]].copy()
        x["team"], x["opp"], x["home"] = g[side], g[opp], side == "home"
        x["gf"], x["ga"] = g["hg" if side == "home" else "ag"], g["ag" if side == "home" else "hg"]
        rows.append(x)
    t = pd.concat(rows, ignore_index=True)
    t = t.merge(box.reset_index(), on=["game_id", "team"], how="left")
    t = t.merge(gbox.reset_index().rename(columns={"ga": "ga_g"}), on=["game_id", "team"], how="left")
    ob = box.reset_index().rename(columns={c: f"{c}_o" for c in box.columns}).rename(columns={"team": "opp"})
    t = t.merge(ob, on=["game_id", "opp"], how="left")
    if pp is not None:
        t = t.merge(pp.reset_index(), on=["game_id", "team"], how="left")
    t["win"] = (t.gf > t.ga).astype(int)
    t["margin"] = t.gf - t.ga
    t["has_box"] = t.sog.notna() & t.sog_o.notna()
    return t.sort_values(["date", "game_id"])


def team_games() -> pd.DataFrame:
    return _team_games(_ver())


@st.cache_data(show_spinner=False)
def _team_seasons(v: str, playoffs: bool) -> pd.DataFrame:
    t = _team_games(v)
    t = t[t.playoffs == playoffs]
    a = t.groupby(["season", "team"]).agg(
        gp=("game_id", "nunique"), w=("win", "sum"), gf=("gf", "sum"), ga=("ga", "sum"), ot=("ot", "sum"),
        sog=("sog", "sum"), sog_a=("sog_o", "sum"), lb=("lb", "sum"), lb_a=("lb_o", "sum"), to=("to", "sum"),
        to_a=("to_o", "sum"), cto=("cto", "sum"), pim=("pim", "sum"), pim_a=("pim_o", "sum"), ppg=("ppg", "sum"),
        ppg_a=("ppg_o", "sum"), shg=("shg", "sum"), fow=("fow", "sum"), foa=("foa", "sum"), ast=("a", "sum"),
        home_w=("win", lambda s: s[t.loc[s.index, "home"]].sum()),
        home_gp=("home", "sum")).reset_index()
    a["l"] = a.gp - a.w
    a["win_pct"] = a.w / a.gp
    a["gf_g"], a["ga_g"] = a.gf / a.gp, a.ga / a.gp
    a["diff_g"] = a.gf_g - a.ga_g
    a["sog_g"], a["sog_a_g"] = a.sog / a.gp, a.sog_a / a.gp
    a["sh_pct"] = a.gf / a.sog
    a["sv_pct"] = 1 - a.ga / a.sog_a
    a["pdo"] = a.sh_pct + a.sv_pct
    a["lb_g"], a["lb_share"] = a.lb / a.gp, a.lb / (a.lb + a.lb_a)
    a["to_g"], a["cto_g"] = a.to / a.gp, a.cto / a.gp
    a["pim_g"], a["pim_a_g"] = a.pim / a.gp, a.pim_a / a.gp
    a["pp_g"], a["ppg_a_g"] = a.ppg / a.gp, a.ppg_a / a.gp
    a["fo_pct"] = a.fow / a.foa
    a["ast_rate"] = a.ast / a.gf          # assists per goal
    a["sog_share"] = a.sog / (a.sog + a.sog_a)
    a["pyth"] = a.gf ** 2.2 / (a.gf ** 2.2 + a.ga ** 2.2)
    a["name"] = a.team.map(TEAM_NAME).fillna(a.team)
    return a


def team_seasons(playoffs: bool = False) -> pd.DataFrame:
    return _team_seasons(_ver(), playoffs)


@st.cache_data(show_spinner=False)
def _player_seasons(v: str, playoffs: bool) -> pd.DataFrame:
    pg = _pg(v)
    pg = pg[pg.playoffs == playoffs]
    a = pg.groupby(["season", "player"]).agg(
        team=("team", lambda s: "/".join(dict.fromkeys(s))), pos=("pos", lambda s: s.mode().iat[0]),
        gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"), sog=("sog", "sum"),
        lb=("lb", "sum"), to=("to", "sum"), cto=("cto", "sum"), blk=("blk", "sum"), pim=("pim", "sum"),
        ppg=("ppg", "sum"), shg=("shg", "sum"), fow=("fow", "sum"), foa=("foa", "sum")).reset_index()
    for c in ["g", "a", "pts", "sog", "lb", "to", "cto", "pim"]:
        a[f"{c}_g"] = a[c] / a.gp
    a["sh_pct"] = a.g / a.sog.where(a.sog > 0)
    a["fo_pct"] = a.fow / a.foa.where(a.foa > 0)
    a["name"] = a.player.map(_players(v)["name"])
    return a


def player_seasons(playoffs: bool = False) -> pd.DataFrame:
    return _player_seasons(_ver(), playoffs)


@st.cache_data(show_spinner=False)
def _goalie_seasons(v: str, playoffs: bool) -> pd.DataFrame:
    gg = _gg(v)
    gg = gg[gg.playoffs == playoffs]
    a = gg.groupby(["season", "player"]).agg(
        team=("team", lambda s: "/".join(dict.fromkeys(s))), gp=("game_id", "nunique"),
        starts=("sec", lambda s: int((s >= 1800).sum())), min=("min", "sum"), sf=("sf", "sum"), sv=("sv", "sum"),
        ga=("ga", "sum"), w=("win", "sum"), l=("loss", "sum"), a=("a", "sum"), lb=("lb", "sum")).reset_index()
    lg = gg.groupby("season").agg(sf=("sf", "sum"), ga=("ga", "sum"))
    lg_sv = 1 - lg.ga / lg.sf
    a["sv_pct"] = a.sv / a.sf.where(a.sf > 0)
    a["gaa"] = a.ga / a["min"].where(a["min"] > 0) * 60
    a["lg_sv"] = a.season.map(lg_sv)
    a["gsaa"] = a.sf * (1 - a.lg_sv) - a.ga        # goals saved above league-average save %
    a["gsaa_60"] = a.gsaa / a["min"].where(a["min"] > 0) * 60
    a["name"] = a.player.map(_players(v)["name"])
    return a


def goalie_seasons(playoffs: bool = False) -> pd.DataFrame:
    return _goalie_seasons(_ver(), playoffs)


def seasons() -> list[int]:
    return sorted(games().season.unique(), reverse=True)


def teams_in(season: int) -> list[str]:
    g = games()
    g = g[g.season == season]
    return sorted(set(g.home) | set(g.away), key=lambda t: TEAM_NAME.get(t, t))


def latest_completed_season() -> int:
    """The current season once it has games, else the last one."""
    return int(max(games().season))


def color(t: str) -> str:
    return COLOR.get(t, "#888888")


def logo_col(df: pd.DataFrame, team_col: str = "team", col: str = " ") -> pd.DataFrame:
    """Logo URL column (first) for st.column_config.ImageColumn; multi-team strings use the last team."""
    df = df.copy()
    df.insert(0, col, df[team_col].astype(str).str.split("/").str[-1].map(LOGO))
    return df


@st.cache_data(show_spinner="Rating players…")
def _ratings(v: str):
    from analytics import ratings as R
    pg = _pg(v)
    gg = _gg(v)
    goals = _load("goals", v)
    P, G = R.game_values(pg, gg, goals)
    board = R.season_board(P, G)
    board["name"] = board.player.map(_players(v)["name"])
    return board, P, G


def ratings():
    """(season board, runner game values, goalie game values)."""
    return _ratings(_ver())


# ---- time windows: Season / Career / Last 5 / Last 10 ------------------------------------------------------
# Last N = each player's (or team's) last N games of the chosen season, so a retired player's old form never
# sits on the same board as this season's. Career = every season, chosen game type.
SCOPES = ["Season", "Career", "Last 5", "Last 10"]


def scope_n(scope: str) -> int | None:
    return int(scope.split()[-1]) if scope.startswith("Last") else None


def scope_label(scope: str, season: int | None) -> str:
    if scope == "Career":
        return f"Career (since {season_label(FIRST_SEASON)})"
    return f"{season_label(season)}" + ("" if scope == "Season" else f" · {scope.lower()} games")


def _window(df: pd.DataFrame, by: str, scope: str, season: int | None) -> pd.DataFrame:
    if scope != "Career":
        df = df[df.season == season]
    df = df.sort_values(["date", "game_id"])
    n = scope_n(scope)
    return df.groupby(by, group_keys=False).tail(n) if n else df


def _last_team(s: pd.Series) -> str:
    return str(s.iloc[-1])


def _all_teams(s: pd.Series) -> str:
    return "/".join(dict.fromkeys(s))


def team_agg(t: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Team totals and rates (offence and defence) over any set of team-game rows."""
    a = t.groupby(keys).agg(
        gp=("game_id", "nunique"), w=("win", "sum"), gf=("gf", "sum"), ga=("ga", "sum"), ot=("ot", "sum"),
        sog=("sog", "sum"), sog_a=("sog_o", "sum"), lb=("lb", "sum"), lb_a=("lb_o", "sum"), to=("to", "sum"),
        to_a=("to_o", "sum"), cto=("cto", "sum"), cto_a=("cto_o", "sum"), pim=("pim", "sum"), pim_a=("pim_o", "sum"),
        ppg=("ppg", "sum"), ppg_a=("ppg_o", "sum"), shg=("shg", "sum"), fow=("fow", "sum"), foa=("foa", "sum"),
        ast=("a", "sum"), blk=("blk", "sum"), blk_n=("blk", "count"), home_gp=("home", "sum"),
        last_date=("date", "max")).reset_index()
    hw = t[t.home].groupby(keys).win.sum()
    a["home_w"] = pd.MultiIndex.from_frame(a[keys]).map(hw.to_dict()).fillna(0) if len(keys) > 1 else a[keys[0]].map(hw).fillna(0)
    a["blk"] = a.blk.where(a.blk_n > 0)
    a["l"] = a.gp - a.w
    a["win_pct"] = a.w / a.gp
    a["gf_g"], a["ga_g"] = a.gf / a.gp, a.ga / a.gp
    a["diff_g"] = a.gf_g - a.ga_g
    a["sog_g"], a["sog_a_g"] = a.sog / a.gp, a.sog_a / a.gp
    a["sh_pct"] = a.gf / a.sog
    a["sv_pct"] = 1 - a.ga / a.sog_a
    a["opp_sh_pct"] = a.ga / a.sog_a
    a["pdo"] = a.sh_pct + a.sv_pct
    a["lb_g"], a["lb_share"], a["lb_a_g"] = a.lb / a.gp, a.lb / (a.lb + a.lb_a), a.lb_a / a.gp
    a["to_g"], a["cto_g"] = a.to / a.gp, a.cto / a.gp
    a["to_a_g"], a["cto_a_g"] = a.to_a / a.gp, a.cto_a / a.gp      # opponent turnovers (forced + unforced), caused by opp
    a["blk_g"] = a.blk / a.gp
    a["pim_g"], a["pim_a_g"] = a.pim / a.gp, a.pim_a / a.gp
    a["pp_g"], a["ppg_a_g"] = a.ppg / a.gp, a.ppg_a / a.gp
    a["fo_pct"] = a.fow / a.foa.where(a.foa > 0)
    a["ast_rate"] = a.ast / a.gf
    a["sog_share"] = a.sog / (a.sog + a.sog_a)
    a["pyth"] = a.gf ** 2.2 / (a.gf ** 2.2 + a.ga ** 2.2)
    if "team" in a:
        a["name"] = a.team.map(TEAM_NAME).fillna(a.team)
    return a


@st.cache_data(show_spinner=False)
def _team_scope(v: str, playoffs: bool, scope: str, season: int | None) -> pd.DataFrame:
    t = _team_games(v)
    t = t[t.playoffs == playoffs]
    w = _window(t, "team", scope, season)
    if w.empty:
        return pd.DataFrame()
    a = team_agg(w, ["team"])
    if scope == "Career":
        s = w.groupby("team").season.agg(["nunique", "min", "max"])
        a["seasons"], a["first"], a["last"] = a.team.map(s["nunique"]), a.team.map(s["min"]), a.team.map(s["max"])
    return a


def team_scope(playoffs: bool, scope: str, season: int | None = None) -> pd.DataFrame:
    """One row per team over a window (Season / Career / Last 5 / Last 10)."""
    return _team_scope(_ver(), playoffs, scope, None if scope == "Career" else int(season))


def player_agg(pg: pd.DataFrame, keys: list[str], team_fn=_all_teams) -> pd.DataFrame:
    a = pg.groupby(keys).agg(
        team=("team", team_fn), pos=("pos", lambda s: s.mode().iat[0]),
        gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"), sog=("sog", "sum"),
        lb=("lb", "sum"), to=("to", "sum"), cto=("cto", "sum"), blk=("blk", "sum"), blk_n=("blk", "count"),
        pim=("pim", "sum"), ppg=("ppg", "sum"), shg=("shg", "sum"), fow=("fow", "sum"), foa=("foa", "sum")).reset_index()
    a["blk"] = a.blk.where(a.blk_n > 0)
    for c in ["g", "a", "pts", "sog", "lb", "to", "cto", "pim", "blk", "ppg"]:
        a[f"{c}_g"] = a[c] / a.gp
    a["sh_pct"] = a.g / a.sog.where(a.sog > 0)
    a["fo_pct"] = a.fow / a.foa.where(a.foa > 0)
    a["fo_g"] = a.foa / a.gp
    a["name"] = a.player.map(players()["name"])
    return a


@st.cache_data(show_spinner=False)
def _player_scope(v: str, playoffs: bool, scope: str, season: int | None) -> pd.DataFrame:
    pg = _pg(v)
    pg = pg[pg.playoffs == playoffs]
    w = _window(pg, "player", scope, season)
    if w.empty:
        return pd.DataFrame()
    if scope == "Career":
        a = player_agg(w, ["player"], _last_team)
        s = w.groupby("player").season.agg(["nunique", "min", "max"])
        a["seasons"], a["first"], a["last"] = a.player.map(s["nunique"]), a.player.map(s["min"]), a.player.map(s["max"])
        return a
    a = player_agg(w, ["player"])
    a.insert(0, "season", season)
    return a


def player_scope(playoffs: bool, scope: str, season: int | None = None) -> pd.DataFrame:
    """One row per runner over a window (Season / Career / Last 5 / Last 10)."""
    return _player_scope(_ver(), playoffs, scope, None if scope == "Career" else int(season))


def goalie_agg(gg: pd.DataFrame, keys: list[str], team_fn=_all_teams) -> pd.DataFrame:
    """Goalie totals; GSAA uses each game's season league save % (gg needs column lg_sv)."""
    gg = gg.assign(xga=gg.sf * (1 - gg.lg_sv), start=(gg.sec >= 1800).astype(int))
    a = gg.groupby(keys).agg(
        team=("team", team_fn), gp=("game_id", "nunique"), starts=("start", "sum"), min=("min", "sum"),
        sf=("sf", "sum"), sv=("sv", "sum"), ga=("ga", "sum"), xga=("xga", "sum"), w=("win", "sum"), l=("loss", "sum"),
        a=("a", "sum"), lb=("lb", "sum")).reset_index()
    a["sv_pct"] = a.sv / a.sf.where(a.sf > 0)
    a["gaa"] = a.ga / a["min"].where(a["min"] > 0) * 60
    a["lg_sv"] = 1 - a.xga / a.sf.where(a.sf > 0)
    a["gsaa"] = a.xga - a.ga
    a["gsaa_60"] = a.gsaa / a["min"].where(a["min"] > 0) * 60
    a["sf_60"] = a.sf / a["min"].where(a["min"] > 0) * 60
    a["name"] = a.player.map(players()["name"])
    return a


@st.cache_data(show_spinner=False)
def _gg_lg(v: str) -> pd.DataFrame:
    gg = _gg(v)
    lg = gg.groupby(["season", "playoffs"]).agg(sf=("sf", "sum"), ga=("ga", "sum"))
    lg_sv = (1 - lg.ga / lg.sf).rename("lg_sv")
    return gg.join(lg_sv, on=["season", "playoffs"])


def goalie_games_lg() -> pd.DataFrame:
    """goalie_games() plus that season's league save % (same game type)."""
    return _gg_lg(_ver())


@st.cache_data(show_spinner=False)
def _goalie_scope(v: str, playoffs: bool, scope: str, season: int | None) -> pd.DataFrame:
    gg = _gg_lg(v)
    gg = gg[gg.playoffs == playoffs]
    w = _window(gg, "player", scope, season)
    if w.empty:
        return pd.DataFrame()
    a = goalie_agg(w, ["player"], _last_team if scope == "Career" else _all_teams)
    if scope != "Career":
        a.insert(0, "season", season)
    return a


def goalie_scope(playoffs: bool, scope: str, season: int | None = None) -> pd.DataFrame:
    return _goalie_scope(_ver(), playoffs, scope, None if scope == "Career" else int(season))
