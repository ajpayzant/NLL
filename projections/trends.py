"""Trends for a slate: form, rare streaks, hit rates, matchups, milestones, team form. Context only, from games
strictly before the slate date; none of it changes a projection (the model already weights recent games), so every
table shows the model's number next to the trend.

NLL seasons are 18 games: "recent" = FORM_N 5 games, "usual" = the BASE_N 20 before those.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORM_N = 5
BASE_N = 20
MIN_BASE = 6
STREAK_LINES = {"pts": (1, 3, 5, 7, 9), "g": (1, 2, 3, 4), "a": (1, 3, 5), "lb": (5, 8), "fow": (10, 15)}
DROUGHT_LINES = {"pts": (1, 3), "g": (1, 2), "a": (1,)}
WORD = {"pts": "points", "g": "goals", "a": "assists", "lb": "loose balls", "fow": "faceoff wins"}
RARE = 0.05
MIN_RUN = 3
RATE_PRIOR = 4
DROUGHT_MIN_RATE = 0.35
MILESTONES = {"pts": 100, "g": 50, "a": 100, "lb": 250, "cto": 50, "fow": 500, "games": 50}
REGULAR_PTS = 2.0


def form(h: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Last FORM_N games vs the BASE_N before them. h: player-game rows (regular season) before the date."""
    x = h[h.player.isin(set(players.player))]
    if x.empty:
        return pd.DataFrame()
    x = x.assign(k=x.groupby("player").cumcount(ascending=False))
    rec, base = x[x.k < FORM_N], x[(x.k >= FORM_N) & (x.k < FORM_N + BASE_N)]
    cols = ["pts", "g", "a", "sog", "lb"]
    r = rec.groupby("player")[cols].mean().add_prefix("r_").join(rec.groupby("player").size().rename("gp_r"))
    b = base.groupby("player")[cols].mean().add_prefix("b_").join(base.groupby("player").size().rename("gp_b"))
    d = r.join(b, how="inner")
    d = d[(d.gp_r >= 3) & (d.gp_b >= MIN_BASE)]
    if d.empty:
        return pd.DataFrame()
    se_p = np.sqrt(d.b_pts.clip(lower=0.5) / d.gp_r)
    se_s = np.sqrt(d.b_sog.clip(lower=0.8) / d.gp_r)
    d["heat"] = 0.6 * (d.r_pts - d.b_pts) / se_p + 0.4 * (d.r_sog - d.b_sog) / se_s
    d["sh_r"] = d.r_g / d.r_sog.replace(0, np.nan)
    d["sh_b"] = d.b_g / d.b_sog.replace(0, np.nan)
    d["driver"] = [_driver(r_) for r_ in d.itertuples()]
    d["log"] = rec.sort_values("date").groupby("player").pts.apply(lambda s: " · ".join(str(int(v)) for v in s))
    pj = players.set_index("player")
    d = d.join(pj[["Player", "Team", "Pos", "pts"]].rename(columns={"pts": "proj_pts"}), how="inner")
    return d.reset_index()


def _driver(r) -> str:
    bits = []
    if r.b_sog > 0 and abs(r.r_sog - r.b_sog) >= max(1.5, 0.3 * r.b_sog):
        bits.append(f"{'more' if r.r_sog > r.b_sog else 'fewer'} shots ({r.r_sog:.1f} vs {r.b_sog:.1f})")
    if pd.notna(r.sh_r) and pd.notna(r.sh_b) and r.r_sog >= 2 and abs(r.sh_r - r.sh_b) >= 0.08:
        bits.append(f"shooting {r.sh_r:.0%} (usually {r.sh_b:.0%})")
    if abs(r.r_a - r.b_a) >= 1.0:
        bits.append(f"{'more' if r.r_a > r.b_a else 'fewer'} assists ({r.r_a:.1f} vs {r.b_a:.1f})")
    return "; ".join(bits) or "no single cause"


def _run(v: np.ndarray) -> int:
    r = v[::-1]
    return int(np.argmin(r)) if not r.all() else len(r)


def streaks(h: pd.DataFrame, players: pd.DataFrame, season: int) -> pd.DataFrame:
    """Active runs this season that are rare for the player (his usual rate ^ run length <= RARE); his rarest
    streak and his rarest drought."""
    ids = set(players.player)
    x = h[h.player.isin(ids) & (h.season == season)]
    if x.empty:
        return pd.DataFrame()
    todo = [("Hot", s, k) for s, ks in STREAK_LINES.items() for k in ks] + \
           [("Cold", s, k) for s, ks in DROUGHT_LINES.items() for k in ks]
    pos_rate = {(s, k): (h[s] >= k).groupby(h.pos).mean() for _, s, k in todo}
    rows = []
    for pid, g in x.groupby("player"):
        g = g.sort_values("date")
        allg = h[h.player == pid].sort_values("date")
        pos = g.pos.iloc[-1]
        best: dict = {}
        for kind, s, k in todo:
            if s == "fow" and g.foa.mean() < 5:
                continue
            hit = (g[s] >= k).to_numpy()
            run = _run(hit if kind == "Hot" else ~hit)
            if run < MIN_RUN:
                continue
            start = g.date.iloc[-run]
            prev = allg[allg.date < start].tail(BASE_N)
            pr = float(pos_rate[(s, k)].get(pos, 0.1))
            rate = (float((prev[s] >= k).sum()) + RATE_PRIOR * pr) / (len(prev) + RATE_PRIOR)
            if kind == "Cold" and rate < DROUGHT_MIN_RATE:
                continue
            odds = (rate if kind == "Hot" else 1 - rate) ** run
            if odds > RARE or (kind in best and odds >= best[kind]["odds"]):
                continue
            w = WORD[s]
            best[kind] = {"player": pid, "kind": kind, "stat": s, "k": k, "games": run, "since": start,
                          "streak": f"o{k - .5:g} {w}" if kind == "Hot" else (f"No {w.rstrip('s')}" if k == 1 else f"u{k - .5:g} {w}"),
                          "during": f"{int(g[s].tail(run).sum())} {w}", "usual": rate, "odds": odds}
        rows += list(best.values())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).join(players.set_index("player")[["Player", "Team", "Pos"]], on="player").sort_values("odds")


def hit_rates(h: pd.DataFrame, players: pd.DataFrame, stat: str, line: float, season: int) -> pd.DataFrame:
    """Share of games over `line` in the last 5, last 10 and this season."""
    ids = set(players.player)
    x = h[h.player.isin(ids)]
    if stat == "fow":
        x = x[x.foa > 0]
    if x.empty:
        return pd.DataFrame()
    g = x.groupby("player")
    over = lambda s: (s > line).mean()  # noqa: E731
    d = pd.DataFrame({"l5": g[stat].apply(lambda s: over(s.tail(5))), "l10": g[stat].apply(lambda s: over(s.tail(10))),
                      "gp10": g[stat].apply(lambda s: len(s.tail(10))),
                      "run": g[stat].apply(lambda s: _run((s > line).to_numpy()))})
    ss = x[x.season == season]
    d["season"] = (ss[stat] > line).groupby(ss.player).mean()
    d["gp_season"] = ss.groupby("player").size()
    return d.join(players.set_index("player")[["Player", "Team", "Pos"]], how="inner").reset_index()


def matchups(h: pd.DataFrame, players: pd.DataFrame, opp: dict, min_gp: int = 3) -> pd.DataFrame:
    """Points per game against tonight's opponent vs against everyone else (all seasons), gap shrunk to zero."""
    pj = players.set_index("player")
    x = h[h.player.isin(pj.index)]
    if x.empty:
        return pd.DataFrame()
    x = x.assign(tonight=x.player.map(lambda p: opp.get(pj.at[p, "Team"], ("",))[0]))
    vs, oth = x[x.opp == x.tonight], x[x.opp != x.tonight]
    a = vs.groupby("player").agg(gp_vs=("game_id", "size"), pts_vs=("pts", "sum"), last=("date", "max"))
    b = oth.groupby("player").agg(pts_o=("pts", "mean"))
    d = a.join(b, how="inner")
    d = d[d.gp_vs >= min_gp]
    if d.empty:
        return d
    d["ppg_vs"] = d.pts_vs / d.gp_vs
    d["score"] = (d.ppg_vs - d.pts_o) * d.gp_vs / (d.gp_vs + 4)
    return d.join(pj[["Player", "Team", "Pos", "pts"]], how="inner").reset_index()


def milestones(h_all: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Career NLL totals within reach tonight (needs <= max(2, projection))."""
    pj = players.set_index("player")
    x = h_all[h_all.player.isin(pj.index)]
    if x.empty:
        return pd.DataFrame()
    tot = x.groupby("player").agg(pts=("pts", "sum"), g=("g", "sum"), a=("a", "sum"), lb=("lb", "sum"), cto=("cto", "sum"),
                                  fow=("fow", "sum"), games=("game_id", "nunique"))
    rows = []
    for pid, r in tot.iterrows():
        for s, every in MILESTONES.items():
            v = int(r[s])
            nxt = (v // every + 1) * every
            need = nxt - v
            proj = 1.0 if s == "games" else float(pj.at[pid, s]) if s in pj.columns and pd.notna(pj.at[pid, s]) else 0.0
            if proj <= 0:
                continue
            if (s == "games" and need == 1) or (s != "games" and need <= max(2, proj) and v >= every * 0.6):
                rows.append({"player": pid, "stat": s, "now": v, "target": nxt, "needs": need, "proj": proj})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).join(pj[["Player", "Team", "Pos"]], on="player")


def team_games(games: pd.DataFrame, pg: pd.DataFrame, day) -> pd.DataFrame:
    """One row per team-game before `day`: goals for/against, shots, faceoffs."""
    g = games[games.date < pd.Timestamp(day)]
    sh = pg.groupby(["game_id", "team"]).agg(sog=("sog", "sum"), fow=("fow", "sum"), foa=("foa", "sum"))
    rows = []
    for side, o, gf, ga in (("home", "away", "hg", "ag"), ("away", "home", "ag", "hg")):
        t = g[["game_id", "date", "season", "playoffs", side, o, gf, ga]].copy()
        t.columns = ["game_id", "date", "season", "playoffs", "team", "opp", "gf", "ga"]
        t["home"] = side == "home"
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    k = list(zip(t.game_id, t.team))
    ko = list(zip(t.game_id, t.opp))
    t["sf"] = sh.sog.reindex(k).to_numpy()
    t["sa"] = sh.sog.reindex(ko).to_numpy()
    t["fow"] = sh.fow.reindex(k).to_numpy()
    t["foa"] = sh.foa.reindex(k).to_numpy()
    return t.sort_values("date")


def team_form(tg: pd.DataFrame, teams, n: int) -> pd.DataFrame:
    x = tg[tg.team.isin(teams)].groupby("team").tail(n)
    g = x.groupby("team")
    d = pd.DataFrame({"gp": g.size(), "w": g.apply(lambda d: int((d.gf > d.ga).sum()), include_groups=False),
                      "gf": g.gf.mean(), "ga": g.ga.mean(), "shot_share": g.sf.sum() / (g.sf.sum() + g.sa.sum()),
                      "fo": g.fow.sum() / g.foa.sum().replace(0, np.nan),
                      "last": g.apply(lambda d: "".join("W" if a > b else "L" for a, b in zip(d.gf, d.ga)),
                                      include_groups=False)})
    d["l"] = d.gp - d.w
    return d.reset_index()
