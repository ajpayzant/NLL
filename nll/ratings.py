"""Player, goalie and team ratings as of a date (only games before it are used).

Runners: recency-weighted per-game rates, shrunk toward a position prior. Shots per game are shrunk lightly
(very repeatable); finishing (goals per shot) heavily (year-to-year r ~0.15); assists, loose balls etc. in between.
Goalies: save % shrunk toward league average by K_SV shots (year-to-year r ~0.2).
Teams: (1) score ratings - weighted ridge fit of goals for/against with home edge; (2) shots-allowed factor
(team defence without the goalie), shrunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FO_K, FO_PRIOR = 20.0, 0.45
RUNNER_STATS = ["sog", "g", "a", "lb", "cto", "to", "pim", "blk", "ppg", "fow", "foa"]


@dataclass
class Params:
    half_life: float = 365.0        # days, player rates
    window_days: int = 365 * 4
    k_sog: float = 4.0              # games of prior for shots / game
    k_shp: float = 120.0            # shots of prior for shooting %
    k_a: float = 6.0                # games of prior for assists / game
    k_misc: float = 6.0             # LB, CTO, TO, PIM, BLK
    k_sv: float = 700.0             # shots of prior for goalie save %
    prior_scale: float = 0.8        # new players start at this share of the position average rate
    team_half_life: float = 730.0
    team_lambda: float = 8.0
    k_def: float = 12.0             # games of prior for the shots-allowed factor
    extra: dict = field(default_factory=dict)


def _w(dates: pd.Series, asof: pd.Timestamp, half: float) -> np.ndarray:
    return 0.5 ** ((asof - dates).dt.days.to_numpy() / half)


def position_priors(pg: pd.DataFrame) -> pd.DataFrame:
    """Per-game averages by position over regulars (10+ games in a season), recent 5 seasons."""
    x = pg[(pg.season >= pg.season.max() - 5) & (pg.pos != "G")]
    gp = x.groupby(["player", "season"]).game_id.transform("size")
    x = x[gp >= 10]
    pri = x.groupby("pos")[RUNNER_STATS].mean()
    pri["shp"] = x.groupby("pos").g.sum() / x.groupby("pos").sog.sum()
    return pri


def runners(pg: pd.DataFrame, asof, P: Params, pri: pd.DataFrame | None = None) -> pd.DataFrame:
    asof = pd.Timestamp(asof)
    h = pg[(pg.date < asof) & (pg.date >= asof - pd.Timedelta(days=P.window_days)) & (pg.pos != "G")]
    if pri is None:
        pri = position_priors(pg[pg.date < asof])
    w = _w(h.date, asof, P.half_life)
    X = h[RUNNER_STATS].fillna(0).to_numpy() * w[:, None]
    agg = pd.DataFrame(X, columns=RUNNER_STATS, index=h.index).assign(w=w, player=h.player.to_numpy()).groupby("player").sum()
    # share of his team's draws in games where the team's faceoffs were recorded
    # (by games played, newest weighted most: roles change quickly - a new specialist takes over within weeks)
    tfo = h.groupby(["game_id", "team"]).foa.transform("sum")
    fr = h[tfo > 0].assign(sh=lambda x: x.foa.fillna(0) / tfo[tfo > 0]).sort_values("date")
    fr = fr.assign(k=fr.groupby("player").cumcount(ascending=False))
    fr = fr[fr.k < 12]
    fw = 0.8 ** fr.k
    fsh = pd.DataFrame(dict(x=fr.sh * fw, w=fw, player=fr.player)).groupby("player").sum()
    agg["fo_share"] = (fsh.x / fsh.w.where(fsh.w > 0)).reindex(agg.index).fillna(0.0)
    last = h.sort_values("date").drop_duplicates("player", keep="last").set_index("player")
    agg["pos"] = last.pos.reindex(agg.index)
    agg["team_last"] = last.team.reindex(agg.index)
    agg["last_date"] = last.date.reindex(agg.index)
    agg["gp"] = h.groupby("player").size().reindex(agg.index)
    gp_season = h[h.season == h.season.max()].groupby("player").size()
    agg["gp_season"] = gp_season.reindex(agg.index).fillna(0)
    return finalize(agg, pri, P)


def finalize(agg: pd.DataFrame, pri: pd.DataFrame, P: Params) -> pd.DataFrame:
    pos = agg.pos.fillna("T").where(agg.pos.fillna("T").isin(pri.index), "T")
    pr = pri.reindex(pos).set_index(agg.index) * P.prior_scale
    pr["shp"] = pri.shp.reindex(pos).to_numpy()          # finishing prior = position average (not scaled)
    r = pd.DataFrame(index=agg.index)
    r["pos"] = pos
    for c in ["team_last", "last_date", "gp", "gp_season"]:
        if c in agg:
            r[c] = agg[c]
    r["n_w"] = agg.w
    r["sog"] = (agg.sog + P.k_sog * pr.sog) / (agg.w + P.k_sog)
    r["shp"] = (agg.g + P.k_shp * pr.shp) / (agg.sog + P.k_shp)
    r["g"] = r.sog * r.shp
    r["a"] = (agg.a + P.k_a * pr.a) / (agg.w + P.k_a)
    for c in ["lb", "cto", "to", "pim", "blk", "ppg"]:
        r[c] = (agg[c] + P.k_misc * pr[c]) / (agg.w + P.k_misc)
    r["fo_pct"] = (agg.fow + 20) / (agg.foa + 40)
    # faceoffs: draws taken per game played and win rate shrunk toward FO_PRIOR by FO_K draws (season-to-season
    # r 0.77 for 100+ draw takers; K and prior picked on next-season error)
    r["foa"] = agg.foa / agg.w.clip(lower=1e-9)
    r["fo_skill"] = (agg.fow + FO_K * FO_PRIOR) / (agg.foa + FO_K)
    r["fo_share"] = agg["fo_share"] if "fo_share" in agg else 0.0
    r["pts"] = r.g + r.a
    return r


def new_runner(pos: str, pri: pd.DataFrame, P: Params) -> pd.Series:
    """Rating for a player with no NLL history (prior only)."""
    agg = pd.DataFrame({c: [0.0] for c in RUNNER_STATS} | {"w": [0.0], "pos": [pos]})
    return finalize(agg, pri, P).iloc[0]


def goalies(gg: pd.DataFrame, asof, P: Params) -> tuple[pd.DataFrame, float]:
    asof = pd.Timestamp(asof)
    h = gg[(gg.date < asof) & (gg.date >= asof - pd.Timedelta(days=P.window_days))]
    rec = gg[(gg.date < asof) & (gg.date >= asof - pd.Timedelta(days=730))]
    lg = rec.sv.sum() / max(rec.sf.sum(), 1)
    w = _w(h.date, asof, P.half_life)
    a = pd.DataFrame(dict(player=h.player, wsv=h.sv.fillna(0) * w, wsf=h.sf.fillna(0) * w, wsec=h.sec.fillna(0) * w, w=w)).groupby("player").sum()
    a["sv"] = (a.wsv + P.k_sv * (lg - 0.01)) / (a.wsf + P.k_sv)   # unknown goalies start a point below average
    last = h.sort_values("date").drop_duplicates("player", keep="last").set_index("player")
    a["team_last"] = last.team.reindex(a.index)
    a["last_date"] = last.date.reindex(a.index)
    a["gp"] = h.groupby("player").size().reindex(a.index)
    a["sf_w"] = a.wsf
    return a[["sv", "team_last", "last_date", "gp", "sf_w"]], lg


def team_games(games: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game with goals and shots for/against."""
    sh = pg.groupby(["game_id", "team"]).sog.sum()
    rows = []
    for side, opp, gf, ga in [("home", "away", "hg", "ag"), ("away", "home", "ag", "hg")]:
        t = games[["game_id", "date", "season", "playoffs", side, opp, gf, ga]].copy()
        t.columns = ["game_id", "date", "season", "playoffs", "team", "opp", "gf", "ga"]
        t["home"] = side == "home"
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t["sf"] = sh.reindex(list(zip(t.game_id, t.team))).to_numpy()
    t["sa"] = sh.reindex(list(zip(t.game_id, t.opp))).to_numpy()
    return t


def teams(tg: pd.DataFrame, asof, P: Params) -> dict:
    """Score ratings (ridge, weighted) + shots-allowed factor. Returns dict with att/def/home/base and helpers."""
    asof = pd.Timestamp(asof)
    h = tg[(tg.date < asof) & (tg.date >= asof - pd.Timedelta(days=365 * 3))]
    names = sorted(set(h.team) | set(h.opp))
    ix = {t: i for i, t in enumerate(names)}
    T = len(names)
    w = _w(h.date, asof, P.team_half_life)
    X = np.zeros((len(h), 2 * T + 2))
    X[np.arange(len(h)), [ix[t] for t in h.team]] = 1
    X[np.arange(len(h)), [T + ix[t] for t in h.opp]] = 1
    X[:, -2] = h.home.to_numpy()
    X[:, -1] = 1
    Pm = np.eye(2 * T + 2) * P.team_lambda
    Pm[-1, -1] = Pm[-2, -2] = 0
    b = np.linalg.solve(X.T @ (X * w[:, None]) + Pm, X.T @ (w * h.gf.to_numpy()))
    att = pd.Series(b[:T], index=names)
    dfn = pd.Series(b[T:2 * T], index=names)
    # shots allowed factor (defence, excluding goalie), shrunk to 1
    hs = h.dropna(subset=["sa"])
    ws = _w(hs.date, asof, P.team_half_life / 2)
    lg_sa = np.average(hs.sa, weights=ws)
    a = pd.DataFrame(dict(team=hs.team, x=hs.sa * ws, w=ws)).groupby("team").sum()
    sa_f = ((a.x + P.k_def * lg_sa) / (a.w + P.k_def)) / lg_sa
    rec = h[h.date >= asof - pd.Timedelta(days=200)]
    env = rec.gf.mean() if len(rec) > 30 else h.gf.mean()
    return dict(att=att, dfn=dfn, home=b[-2], base=b[-1], sa_f=sa_f, lg_sa=lg_sa, env=env)


def team_xg(TR: dict, home: str, away: str) -> tuple[float, float]:
    """Score-rating expected goals (home, away)."""
    a, d = TR["att"], TR["dfn"]
    eh = TR["base"] + TR["home"] + a.get(home, 0) + d.get(away, 0)
    ea = TR["base"] + a.get(away, 0) + d.get(home, 0)
    return float(eh), float(ea)
