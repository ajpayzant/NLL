"""Same-game parlays and correlations from one game's simulations (project.compact_draws).

A leg is a dict; leg_mask(D, leg) is a boolean array over the simulations where the leg wins, so a parlay's TRUE
probability is the share of simulations where every leg wins. Pricing the legs separately and multiplying ignores how
they move together (a player's points and his team's total, ...); joint / independent is that correlation effect.

Legs ("side" is "home" / "away"; lines are half-points):
    {"type": "moneyline", "side"}
    {"type": "spread", "side", "line"}                      side's margin + line > 0  (line -1.5 = wins by 2+)
    {"type": "total", "ou": "over"|"under", "line"}
    {"type": "team_total", "side", "ou", "line"}            full game, OT included
    {"type": "period", "period": "Q1".."Q4"|"1st half"|"2nd half", "market": "winner"|"spread"|"total",
     "pick": "home"|"away"|"tie" (winner), "side"+"line" (spread), "ou"+"line" (total)}      regulation only
    {"type": "first_team", "side"}                          first team to score
    {"type": "prop", "player", "stat", "ou", "line"}        runner stat (g a pts sog lb cto to pim fow) or goalie sv / ga
    {"type": "first_scorer" | "last_scorer", "player"}      last includes the OT winner
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIOD_IX = {"Q1": [0], "Q2": [1], "Q3": [2], "Q4": [3], "1st half": [0, 1], "2nd half": [2, 3]}


def _stat(D: dict, player: int, stat: str) -> np.ndarray:
    for t, g in D["goalies"].items():
        if g["goalie"] == player and stat in ("sv", "ga"):
            return g[stat].astype(np.int64)
    i = D["ids"].index(int(player))
    if stat == "pts":
        return D["P"][i, D["stats"].index("g")].astype(np.int64) + D["P"][i, D["stats"].index("a")].astype(np.int64)
    return D["P"][i, D["stats"].index(stat)].astype(np.int64)


def _ou(x: np.ndarray, ou: str, line: float) -> np.ndarray:
    return x > line if ou == "over" else x < line


def leg_mask(D: dict, leg: dict) -> np.ndarray:
    sh, sa = D["sh"].astype(np.int64), D["sa"].astype(np.int64)
    t = leg["type"]
    home = leg.get("side") == "home"
    if t == "moneyline":
        return sh > sa if home else sa > sh
    if t == "spread":
        m = sh - sa if home else sa - sh
        return m + float(leg["line"]) > 0
    if t == "total":
        return _ou(sh + sa, leg["ou"], float(leg["line"]))
    if t == "team_total":
        return _ou(sh if home else sa, leg["ou"], float(leg["line"]))
    if t == "period":
        ix = PERIOD_IX[leg["period"]]
        h = D["hq"][:, ix].astype(np.int64).sum(1)
        a = D["aq"][:, ix].astype(np.int64).sum(1)
        if leg["market"] == "winner":
            return {"home": h > a, "away": a > h, "tie": h == a}[leg["pick"]]
        if leg["market"] == "spread":
            m = h - a if home else a - h
            return m + float(leg["line"]) > 0
        return _ou(h + a, leg["ou"], float(leg["line"]))
    if t == "first_team":
        return D["first_team"] == (1 if home else 0)
    if t == "prop":
        return _ou(_stat(D, int(leg["player"]), leg["stat"]), leg["ou"], float(leg["line"]))
    if t == "first_scorer":
        return D["first_scorer"] == int(leg["player"])
    if t == "last_scorer":
        return D["last_scorer"] == int(leg["player"])
    raise ValueError(f"unknown leg type {t}")


def price(D: dict, legs: list[dict]) -> dict:
    """Joint TRUE probability, each leg alone, the product of the legs priced independently, and joint / product."""
    if not legs:
        return dict(joint=np.nan, legs=[], independent=np.nan, effect=np.nan, n=len(D["sh"]))
    masks = [leg_mask(D, l) for l in legs]
    each = [float(m.mean()) for m in masks]
    joint = float(np.logical_and.reduce(masks).mean())
    ind = float(np.prod(each))
    return dict(joint=joint, legs=each, independent=ind, effect=joint / ind if ind > 0 else np.nan, n=len(D["sh"]),
                hits=int(np.logical_and.reduce(masks).sum()))


def corr_table(D: dict, players: list[int], names: dict) -> pd.DataFrame:
    """For each player: correlation of his points with his team winning, the game total, his team's goals and the
    opponent's goals."""
    sh, sa = D["sh"].astype(float), D["sa"].astype(float)
    rows = []
    for p in players:
        i = D["ids"].index(int(p))
        home = D["team"][i] == D["home"]
        pts = _stat(D, p, "pts").astype(float)
        win = (sh > sa) if home else (sa > sh)
        tg, og = (sh, sa) if home else (sa, sh)
        c = lambda y: float(np.corrcoef(pts, y)[0, 1]) if pts.std() > 0 and np.std(y) > 0 else np.nan  # noqa: E731
        rows.append(dict(player=p, Player=names.get(p, str(p)), Team=D["team"][i], pts=pts.mean(), win=c(win.astype(float)),
                         total=c(sh + sa), team_goals=c(tg), opp_goals=c(og)))
    return pd.DataFrame(rows)


def corr_matrix(D: dict, players: list[int], stat: str = "pts") -> pd.DataFrame:
    X = np.stack([_stat(D, p, stat).astype(float) for p in players])
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.corrcoef(X)
    return pd.DataFrame(M, index=players, columns=players)
