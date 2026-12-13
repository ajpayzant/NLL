"""Game model + simulation.

Expected goals per team (log-linear Poisson model fitted walk-forward, nll/fit.py):
    log mu = b0 + b1 log(score-rating xG) + b2 log(lineup goal rate, scaled to the scoring level)
             + b3 log((1 - opp goalie sv%) / (1 - league sv%)) + b4 log(opp shots-allowed factor) + b5 home
Team adjustments (user overrides) are applied on top in goals: attack +x adds x to this team's expected goals,
defence -x removes x from the opponent's.
Scores: independent Poisson per team (measured home/away correlation 0.03) with extra weight on regulation ties so
their frequency matches history; ties go to sudden-death OT (home wins ~51%), which adds one goal to the winner.
Players: team goals split over dressed runners by share = rating^GAMMA (renormalised, fitted so star tails match);
assists = team assists (goals x assists-per-goal) split the same way; shots from team shot volume (lineup shot
rating x opponent shots-allowed factor). Loose balls, caused turnovers, turnovers, PIM: Poisson around the rating
(scaled by game pace). Goalie saves = opponent shots - goals allowed, all from the same simulation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .paths import LAKE

GAMMA = 1.15
COEF_FILE = LAKE / "model_coef.json"
DEFAULT_COEF = dict(b=[0.9416, 0.2059, 0.3985, 1.0231, 1.2774, 0.0195], tie_boost=0.5, ot_home=0.51, apg=1.56)
SIM_STATS = ["g", "a", "pts", "sog", "lb", "cto", "to", "pim"]


def coef() -> dict:
    if COEF_FILE.exists():
        return {**DEFAULT_COEF, **json.loads(COEF_FILE.read_text())}
    return DEFAULT_COEF


@dataclass
class TeamSide:
    team: str
    runners: pd.DataFrame        # index player; name,pos,sog,shp,g,a,lb,cto,to,pim (override-adjusted)
    goalie: int | None
    goalie_sv: float
    saf: float                   # this team's shots-allowed factor (its defence, 1 = average)
    att_adj: float = 0.0         # user: + goals for this team
    def_adj: float = 0.0         # user: + goals allowed by this team (negative = better defence)
    source: str = "last game"
    info: dict = field(default_factory=dict)


def expected_goals(score_xg, lineup_g, lineup_mean, env, opp_sv, lg_sv, opp_saf, home, C=None) -> float:
    C = C or coef()
    lin = lineup_g / lineup_mean * env
    x = np.array([1, np.log(max(score_xg, 4)), np.log(max(lin, 3)), np.log((1 - opp_sv) / (1 - lg_sv)),
                  np.log(opp_saf), float(home)])
    return float(np.exp(x @ np.array(C["b"])))


def score_matrix(mh, ma, C=None, max_g=40):
    from scipy.stats import poisson
    C = C or coef()
    M = np.outer(poisson.pmf(np.arange(max_g + 1), mh), poisson.pmf(np.arange(max_g + 1), ma))
    M[np.diag_indices_from(M)] *= 1 + C["tie_boost"]
    return M / M.sum()


def sim_scores(mh, ma, n, rng, C=None):
    """Regulation goals drawn from the tie-boosted score matrix; OT adds one goal to the winner.
    Returns (home_full, away_full, home_reg, away_reg, ot_flag)."""
    C = C or coef()
    M = score_matrix(mh, ma, C)
    k = rng.choice(M.size, size=n, p=M.ravel())
    h, a = np.divmod(k, M.shape[1])
    ot = h == a
    hw = rng.random(n) < C["ot_home"]
    hf, af = h + (ot & hw), a + (ot & ~hw)
    return hf, af, h, a, ot


def markets(sh, sa, ot=None, rh=None, ra=None) -> dict:
    """Moneyline, balanced spread and total, alternates - from simulated full-game scores."""
    tot, mar = sh + sa, sh - sa
    p_home = float((mar > 0).mean())
    total_line = float(np.floor(np.median(tot)) + 0.5)
    fav_home = mar.mean() >= 0
    fm = mar if fav_home else -mar
    spread = max(1.5, float(np.floor(np.median(fm)) + 0.5)) if np.median(fm) > 1 else 1.5
    out = dict(p_home=p_home, total=total_line, p_over=float((tot > total_line).mean()), fav_home=bool(fav_home),
               spread=spread, p_fav_cover=float((fm > spread).mean()),
               alt_tot={float(t): float((tot > t).mean()) for t in np.arange(total_line - 5, total_line + 6)},
               alt_spr={float(k): float((fm > k).mean()) for k in np.arange(0.5, 7.0)},
               exp_total=float(tot.mean()), exp_margin=float(mar.mean()))
    if ot is not None:
        out["p_ot"] = float(ot.mean())
        out["p_home_reg"] = float((rh > ra).mean())
        out["p_away_reg"] = float((ra > rh).mean())
    return out


def simulate_game(H: TeamSide, A: TeamSide, mh: float, ma: float, n: int = 10000, seed: int = 0, C=None) -> dict:
    """Full game simulation: scores and every player's stat distribution, all consistent."""
    C = C or coef()
    rng = np.random.default_rng(seed)
    hf, af, hr, ar, ot = sim_scores(mh, ma, n, rng, C)
    players = {}
    goalies = {}
    team_tot = {}
    for S, O, G_reg, G_opp in [(H, A, hr, ar), (A, H, ar, hr)]:
        r = S.runners
        G = G_reg + ((S is H) & ot & (hf > hr)) + ((S is A) & ot & (af > ar))     # include OT winner
        G = np.asarray(G, dtype=np.int64)
        wg = r.g.clip(1e-4).to_numpy() ** GAMMA
        wa = r.a.clip(1e-4).to_numpy() ** GAMMA
        ws = r.sog.clip(1e-4).to_numpy() ** GAMMA
        goals = rng.multinomial(G, wg / wg.sum())
        A_ = rng.binomial(2 * G, C["apg"] / 2)
        assists = rng.multinomial(A_, wa / wa.sum())
        S_tot = np.maximum(G, rng.poisson(max(r.sog.sum() * O.saf, 1.0), n))
        shots = goals + rng.multinomial(S_tot - G, ws / ws.sum())
        misc = {c: rng.poisson(np.clip(r[c].fillna(0).to_numpy(), 0, None), (n, len(r))) for c in ["lb", "cto", "to", "pim"]}
        for k, pid in enumerate(r.index):
            players[pid] = dict(g=goals[:, k], a=assists[:, k], pts=goals[:, k] + assists[:, k], sog=shots[:, k],
                                **{c: misc[c][:, k] for c in misc})
        team_tot[S.team] = dict(g=G, sog=S_tot)
    for S, O in [(H, A), (A, H)]:
        shots_ag = team_tot[O.team]["sog"]
        ga = team_tot[O.team]["g"]
        goalies[S.goalie] = dict(sv=shots_ag - ga, ga=ga, sf=shots_ag)
    return dict(sh=hf.astype(np.int16), sa=af.astype(np.int16), ot=ot, rh=hr.astype(np.int16), ra=ar.astype(np.int16),
                players=players, goalies=goalies, team_tot=team_tot, mu_h=mh, mu_a=ma)


def ladder(x: np.ndarray, kmax: int | None = None) -> list[float]:
    """P(X >= k) for k = 1..kmax."""
    kmax = kmax or int(min(max(np.percentile(x, 99.9), 1), 60))
    c = np.bincount(np.asarray(x, dtype=np.int64), minlength=kmax + 2)
    sf = 1 - np.cumsum(c) / len(x)
    return [float(sf[k - 1]) for k in range(1, kmax + 1)]


def balanced_line(lad: list[float]) -> float:
    """Half-point line whose over is closest to 50%."""
    if not lad:
        return 0.5
    best = min(range(len(lad)), key=lambda i: abs(lad[i] - 0.5))
    return best + 0.5
