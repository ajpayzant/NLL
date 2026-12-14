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
Faceoffs: a draw opens each quarter and follows every goal, so draws per team-game = a + b x regulation goals
(+ OT opener), fitted on 2022-2026 box scores (r 0.99 with total goals). Each team's draws go to its dressed
faceoff takers by their recent draws per game; each draw is won by log5 of the two takers' shrunk FO%.
Quarters: regulation goals split over Q1-Q4 by historical quarter shares (goals.parquet, 2019-); first and last goal
from the order of goals within the simulated quarters (the OT winner is always the last goal); the scorer of a goal
is drawn from that team's simulated goal scorers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .paths import LAKE

GAMMA = 1.15
COEF_FILE = LAKE / "model_coef.json"
DEFAULT_COEF = dict(b=[0.9416, 0.2059, 0.3985, 1.0231, 1.2774, 0.0195], tie_boost=0.5, ot_home=0.51, apg=1.56,
                    # draws per team-game = fo_a + fo_b * regulation goals + fo_ot * OT (+ N(0, fo_sd), rounded)
                    fo_a=4.335, fo_b=0.981, fo_ot=0.968, fo_sd=0.55, fo_other=0.30, fo_min_share=0.03, fo_rest=0.03, fo_conc=9.0,
                    fo_shock=0.45,
                    q_share=[0.2402, 0.2703, 0.2322, 0.2573])
SIM_STATS = ["g", "a", "pts", "sog", "lb", "cto", "to", "pim", "fow"]
DRAW_STATS = ["g", "a", "sog", "lb", "cto", "to", "pim", "fow"]      # per-sim player arrays kept for parlays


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


def log5(p, q):
    """Chance a taker with win rate p beats one with q (both vs an average taker)."""
    return p * (1 - q) / np.clip(p * (1 - q) + q * (1 - p), 1e-9, None)


def _takers(S: TeamSide, C) -> tuple[list, np.ndarray, np.ndarray]:
    """Faceoff takers among the dressed runners: (ids, expected share of the team's draws, FO skill). Shares come from
    each player's recent share of his team's draws; the last slot is 'everyone else' (draws the regular takers don't
    cover, e.g. after a taker is thrown out) at a low win rate."""
    r = S.runners
    sh = r["fo_share"].fillna(0).to_numpy() if "fo_share" in r else np.zeros(len(r))
    sk = r["fo_skill"].fillna(0.45).to_numpy() if "fo_skill" in r else np.full(len(r), 0.45)
    keep = sh >= C["fo_min_share"]
    ids = list(r.index[keep])
    w = sh[keep]
    if w.sum() >= 0.6:            # regular takers dressed: they take the draws (renormalised), a few go elsewhere
        share = np.append(w / w.sum() * (1 - C["fo_rest"]), C["fo_rest"])
    else:                         # nobody who usually takes draws: the rest go to the 'everyone else' slot
        share = np.append(w, 1 - w.sum())
    return ids, share, np.append(sk[keep], C["fo_other"])


def faceoffs(H: TeamSide, A: TeamSide, reg_total, ot, rng, C=None):
    """Simulated draws per game and each taker's wins. Returns {pid: (wins, taken)}, draws per sim.
    Game-to-game spread beyond binomial (measured: win-rate variance 2.4x binomial, main taker's share sd 0.13):
    each sim draws the takers' shares from a Dirichlet around the expected shares and a matchup shock on the
    logit of every pairing's win chance."""
    C = C or coef()
    n = len(reg_total)
    d = np.rint(C["fo_a"] + C["fo_b"] * reg_total + C["fo_ot"] * ot + rng.normal(0, C["fo_sd"], n))
    d = np.maximum(d, 4).astype(np.int64)
    hi, hs, hk = _takers(H, C)
    ai, as_, ak = _takers(A, C)
    hsx = rng.dirichlet(np.maximum(hs * C["fo_conc"], 1e-3), n)
    asx = rng.dirichlet(np.maximum(as_ * C["fo_conc"], 1e-3), n)
    pair = (hsx[:, :, None] * asx[:, None, :]).reshape(n, -1)
    pair /= pair.sum(1, keepdims=True)
    N = rng.multinomial(d, pair)                                      # draws per (home taker, away taker)
    lg = np.log(log5(hk[:, None], ak[None, :]).ravel() / (1 - log5(hk[:, None], ak[None, :]).ravel()))
    pw = 1 / (1 + np.exp(-(lg[None, :] + rng.normal(0, C["fo_shock"], (n, 1)))))
    W = rng.binomial(N, pw)
    N = N.reshape(n, len(hs), len(as_))
    W = W.reshape(n, len(hs), len(as_))
    out = {}
    for k, pid in enumerate(hi):
        out[pid] = (W[:, k, :].sum(1), N[:, k, :].sum(1))
    for k, pid in enumerate(ai):
        out[pid] = ((N - W)[:, :, k].sum(1), N[:, :, k].sum(1))
    return out, d


def _order(hq, aq, ot, hw_ot, rng):
    """First / last goal team from simulated quarter goals: 1 home, 0 away, -1 no goal."""
    n = len(hq)
    tq = hq + aq
    anyg = tq > 0
    has = anyg.any(1)
    fq = np.argmax(anyg, 1)
    lq = 3 - np.argmax(anyg[:, ::-1], 1)
    r = np.arange(n)
    pf = np.where(has, hq[r, fq] / np.maximum(tq[r, fq], 1), 0.5)
    pl = np.where(has, hq[r, lq] / np.maximum(tq[r, lq], 1), 0.5)
    first = np.where(has, (rng.random(n) < pf).astype(np.int8), np.where(ot, hw_ot.astype(np.int8), -1))
    last = np.where(ot, hw_ot.astype(np.int8), np.where(has, (rng.random(n) < pl).astype(np.int8), -1))
    return first.astype(np.int8), last.astype(np.int8)


def _pick_scorer(goals: np.ndarray, rows: np.ndarray, rng) -> np.ndarray:
    """For each sim in rows, index of the player who scored a goal picked uniformly from the team's goals."""
    g = goals[rows]
    tot = g.sum(1)
    u = rng.random(len(rows)) * tot
    cs = np.cumsum(g, 1)
    k = (cs <= u[:, None]).sum(1)
    return np.where(tot > 0, np.minimum(k, g.shape[1] - 1), -1)


def simulate_game(H: TeamSide, A: TeamSide, mh: float, ma: float, n: int = 10000, seed: int = 0, C=None) -> dict:
    """Full game simulation: scores, quarters, goal order and every player's stat distribution, all consistent."""
    C = C or coef()
    rng = np.random.default_rng(seed)
    hf, af, hr, ar, ot = sim_scores(mh, ma, n, rng, C)
    players = {}
    goalies = {}
    team_tot = {}
    goal_mat = {}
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
        goal_mat[S.team] = (list(r.index), goals)
    # faceoffs follow the simulated score
    fo, draws = faceoffs(H, A, hr + ar, ot, rng, C)
    zero = np.zeros(n, dtype=np.int64)
    for pid, d in players.items():
        w, t = fo.get(pid, (zero, zero))
        d["fow"], d["foa"] = w, t
    # quarters (regulation) and goal order
    q = np.asarray(C["q_share"], dtype=float)
    q = q / q.sum()
    hq = rng.multinomial(hr.astype(np.int64), q)
    aq = rng.multinomial(ar.astype(np.int64), q)
    hw_ot = ot & (hf > hr)
    first, last = _order(hq, aq, ot, hw_ot, rng)
    scorers = {}
    for tag, team_side in (("first", first), ("last", last)):
        who = np.full(n, -1, dtype=np.int64)
        for flag, S in ((1, H), (0, A)):
            rows = np.where(team_side == flag)[0]
            if len(rows):
                ids, gm = goal_mat[S.team]
                k = _pick_scorer(gm, rows, rng)
                who[rows] = np.where(k >= 0, np.asarray(ids, dtype=np.int64)[np.maximum(k, 0)], -1)
        scorers[tag] = who
    for S, O in [(H, A), (A, H)]:
        shots_ag = team_tot[O.team]["sog"]
        ga = team_tot[O.team]["g"]
        goalies[S.goalie] = dict(sv=shots_ag - ga, ga=ga, sf=shots_ag)
    return dict(sh=hf.astype(np.int16), sa=af.astype(np.int16), ot=ot, rh=hr.astype(np.int16), ra=ar.astype(np.int16),
                hq=hq.astype(np.int8), aq=aq.astype(np.int8), first_team=first, last_team=last,
                first_scorer=scorers["first"], last_scorer=scorers["last"], draws=draws.astype(np.int16),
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


PERIODS = {"Q1": [0], "Q2": [1], "Q3": [2], "Q4": [3], "1st half": [0, 1], "2nd half": [2, 3]}


def period_markets(sim: dict, H: TeamSide, A: TeamSide) -> dict:
    """Quarter and half markets (regulation only: OT is not part of Q4 / the 2nd half), first team to score, first and
    last goal scorer (last includes OT)."""
    hq, aq = sim["hq"].astype(np.int64), sim["aq"].astype(np.int64)
    out = {}
    for lab, ix in PERIODS.items():
        h, a = hq[:, ix].sum(1), aq[:, ix].sum(1)
        d, t = h - a, h + a
        fav_home = d.mean() >= 0
        fm = d if fav_home else -d
        spread = min(np.arange(0.5, 8.0), key=lambda k: abs((fm > k).mean() - 0.5)) if (fm > 0.5).mean() > 0.5 else 0.5
        spread = float(spread)
        tl = float(min(np.arange(0.5, 40.0), key=lambda k: abs((t > k).mean() - 0.5)))
        out[lab] = dict(p_home=float((d > 0).mean()), p_tie=float((d == 0).mean()), p_away=float((d < 0).mean()),
                        exp_home=float(h.mean()), exp_away=float(a.mean()), total=tl, p_over=float((t > tl).mean()),
                        fav_home=bool(fav_home), spread=spread, p_fav_cover=float((fm > spread).mean()),
                        alt_tot={float(x): float((t > x).mean()) for x in np.arange(max(tl - 2, 0.5), tl + 3)})
    ft, lt = sim["first_team"], sim["last_team"]
    out["first_team"] = dict(home=float((ft == 1).mean()), away=float((ft == 0).mean()), none=float((ft < 0).mean()))
    out["last_team"] = dict(home=float((lt == 1).mean()), away=float((lt == 0).mean()))
    for tag in ("first", "last"):
        s = pd.Series(sim[f"{tag}_scorer"])
        out[f"{tag}_scorer"] = {int(k): float(v) for k, v in s[s >= 0].value_counts(normalize=False).div(len(s)).items()}
    return out
