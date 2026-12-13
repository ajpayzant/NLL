"""Game model + simulation.

Expected goals per team (log-linear Poisson model fitted walk-forward, nll/fit.py):
    log mu = b0 + b1 log(score-rating xG) + b2 log(lineup goal rate, scaled to the scoring level)
             + b3 log((1 - opp goalie sv%) / (1 - league sv%)) + b4 log(opp shots-allowed factor) + b5 home
Scores: independent Poisson per team (measured home/away correlation 0.03), with an extra tie mass so regulation
ties match history (11.3% vs 8.5% for plain Poisson); ties go to sudden-death OT (home wins ~51%).
Players: team goals split over dressed runners by share = rate^GAMMA (renormalised); assists = team assists
(team goals x assists-per-goal) split the same way; shots from team shot volume. Goalie saves = opp shots - goals.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ratings as R
from .paths import LAKE

GAMMA = 1.15
COEF_FILE = LAKE / "model_coef.json"
DEFAULT_COEF = dict(b=[0.918, 0.213, 0.399, 1.091, 1.273, 0.02], tie_boost=0.5, ot_home=0.51, apg=1.56,
                    sog_per_goal=4.45)


def coef() -> dict:
    if COEF_FILE.exists():
        return {**DEFAULT_COEF, **json.loads(COEF_FILE.read_text())}
    return DEFAULT_COEF


@dataclass
class TeamSide:
    team: str
    runners: pd.DataFrame        # index player; columns name,pos,sog,g,a,lb,cto,to,pim,... (already override-adjusted)
    goalie: int | None
    goalie_sv: float
    saf: float                   # this team's shots-allowed factor (its defence)


def expected_goals(score_xg: float, lineup_g: float, lineup_mean: float, env: float, opp_sv: float, lg_sv: float,
                   opp_saf: float, home: bool, C: dict | None = None) -> float:
    C = C or coef()
    b = C["b"]
    lin = lineup_g / lineup_mean * env
    x = np.array([1, np.log(max(score_xg, 4)), np.log(max(lin, 3)), np.log((1 - opp_sv) / (1 - lg_sv)), np.log(opp_saf), float(home)])
    return float(np.exp(x @ np.array(b)))


def score_matrix(mh: float, ma: float, C: dict | None = None, max_g: int = 40) -> np.ndarray:
    """P(home=i, away=j) in regulation: independent Poisson, extra tie mass (diagonal inflation), renormalised."""
    from scipy.stats import poisson
    C = C or coef()
    ph = poisson.pmf(np.arange(max_g + 1), mh)
    pa = poisson.pmf(np.arange(max_g + 1), ma)
    M = np.outer(ph, pa)
    M[np.diag_indices_from(M)] *= 1 + C["tie_boost"]
    return M / M.sum()


def game_summary(mh: float, ma: float, C: dict | None = None) -> dict:
    C = C or coef()
    M = score_matrix(mh, ma, C)
    n = M.shape[0]
    i, j = np.indices(M.shape)
    p_tie = M[i == j].sum()
    p_h = M[i > j].sum() + p_tie * C["ot_home"]
    marg = i - j
    tot = i + j
    out = dict(xg_home=mh, xg_away=ma, p_home=p_h, p_away=1 - p_h, p_ot=p_tie, p_home_reg=M[i > j].sum(), p_away_reg=M[i < j].sum(),
               exp_total=float((tot * M).sum() + p_tie), exp_margin=float((marg * M).sum() + p_tie * (2 * C["ot_home"] - 1)))
    # full-game margin/total distributions (OT adds one goal to the winner)
    fm = {}
    ft = {}
    for a in range(n):
        for b in range(n):
            p = M[a, b]
            if p < 1e-9:
                continue
            if a == b:
                for d_, q in [(1, C["ot_home"]), (-1, 1 - C["ot_home"])]:
                    fm[d_] = fm.get(d_, 0) + p * q
                    ft[a + b + 1] = ft.get(a + b + 1, 0) + p * q
            else:
                fm[a - b] = fm.get(a - b, 0) + p
                ft[a + b] = ft.get(a + b, 0) + p
    out["margin_dist"] = fm
    out["total_dist"] = ft
    return out


def simulate_players(side: TeamSide, opp: TeamSide, mu_for: float, mu_against: float, n: int = 20000,
                     seed: int = 0, C: dict | None = None) -> pd.DataFrame:
    """Monte Carlo player stat distributions for one team given expected goals for/against."""
    C = C or coef()
    rng = np.random.default_rng(seed)
    r = side.runners
    G = rng.poisson(mu_for, n)
    wg = r.g.clip(1e-4).to_numpy() ** GAMMA
    wa = r.a.clip(1e-4).to_numpy() ** GAMMA
    ws = r.sog.clip(1e-4).to_numpy() ** GAMMA
    sg, sa, ss = wg / wg.sum(), wa / wa.sum(), ws / ws.sum()
    goals = rng.multinomial(G, sg)                               # n x players
    # assists: each goal has 0/1/2 assists (measured 7.7% / 28.6% / 63.6%), never the scorer - approximate
    # by team assists ~ Binomial(2G, apg/2) split by assist share
    A = rng.binomial(2 * G, C["apg"] / 2)
    assists = rng.multinomial(A, sa)
    # shots: team shots ~ goals + extra misses; team shot volume from lineup rate x opponent defence
    team_sog = r.sog.sum() * opp.saf
    S = np.maximum(G, rng.poisson(team_sog, n))
    shots = rng.multinomial(S, ss)
    lb = rng.poisson(r.lb.to_numpy(), (n, len(r)))
    pts = goals + assists
    out = []
    for k, pid in enumerate(r.index):
        out.append(dict(player=pid, team=side.team, g=goals[:, k], a=assists[:, k], pts=pts[:, k], sog=shots[:, k], lb=lb[:, k]))
    sims = {o["player"]: o for o in out}
    return sims


def goalie_saves(side: TeamSide, opp: TeamSide, mu_against: float, n: int = 20000, seed: int = 1):
    rng = np.random.default_rng(seed)
    GA = rng.poisson(mu_against, n)
    shots = np.maximum(GA, rng.poisson(opp.runners.sog.sum() * side.saf, n))
    return shots - GA, GA


def lines_from_sims(arr: np.ndarray, lines) -> dict:
    return {f"o{L - 0.5:g}": float((arr >= L).mean()) for L in lines}
