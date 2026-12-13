"""NLL player value: Goals Added per game above Replacement (GAR), one scale for every position.

A performance record (what a player's games were worth), not a forecast. Built like PLL performance PAR, in
goals because NLL scoring has no two-point shots:

  Scoring     every shot on goal is worth the league's goals-per-shot-on-goal (the shot's expected goals);
              the result (goal or save) is split 50/50 between shooter (Finishing) and goalie (Saves), so no goal
              is booked twice.
  Assists     an assisted goal hands ASSIST_SHARE of its value to the passers (A1 0.20, A2 0.10 when the
              second assist exists), taken out of the scorer's credit, so a goal still totals 1.
  Shot volume each shot on goal earns its expected goals (league goals per SOG) minus the share of a
              possession it uses up.
  Possession  loose balls, caused turnovers, turnovers, blocked shots and faceoffs, at the value of a possession
              (V = league goals per possession) times what each event is measured to be worth on the scoreboard.
  Penalties   penalty minutes at the league's power-play goals per penalty minute.
  Saves       goalie: half of goals saved above league-average save % on the shots he faced; a quarter of that
              half goes to the defence that dressed (D and transition), shared equally, like PLL's 25% split.

GAR/g = value per game minus the position's replacement level: the 20th percentile of regulars at the position
over the last three seasons (PLL's rule). The checks are in research/analytics_rating_check.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POSS_PER_TEAM_GAME = 48.0      # NLL possessions per team per game (30-second shot clock, ~22 goals, ~51 SOG)
# Possession events are credited at V (goals per possession) times the share below. The shares are MEASURED, not
# assumed: regressing game margin on team event differences (2016-26, research/analytics_rating_check.py) gives
# ~0.057 goals per loose ball and ~0.055 per caused turnover (= 0.24 / 0.23 of V). Turnovers barely move the
# margin once the rest is known (busy teams have more possessions AND more turnovers); faceoff wins even less.
LB_SHARE = 0.24
CTO_SHARE = 0.23
TO_SHARE = 0.10
FO_SHARE = 0.05
BLK_VALUE = 0.10               # goals per blocked shot (roughly the expected goals of a shot attempt)
SHOT_COST = 0.3                # possession value a shot on goal uses up (most saves are held; rebounds are live)
ASSIST_A1, ASSIST_A2 = 0.20, 0.10
SHOOTER_SHARE = 0.5            # result of a shot on goal: shooter half, goalie half
SAVE_DEF_SHARE = 0.25          # of the goalie's half, the share moved to the dressed defence
REPLACEMENT_PCTL = 0.20
REPLACEMENT_SEASONS = 3
MIN_GAMES_REG = 8              # a "regular" for the replacement level

COMPONENTS = {"c_shoot": "Shot volume", "c_finish": "Finishing", "c_assist": "Assists", "c_lb": "Loose balls",
              "c_cto": "Caused TOs", "c_to": "Turnovers", "c_blk": "Blocks", "c_fo": "Faceoffs", "c_pen": "Penalties",
              "c_def": "Team defence", "c_goalie": "Saves"}


def league_rates(pg: pd.DataFrame, gg: pd.DataFrame, goals: pd.DataFrame) -> pd.DataFrame:
    """Per-season constants: goals per SOG, save %, possession value, power-play goals per penalty minute."""
    s = pg.groupby("season").agg(g=("g", "sum"), sog=("sog", "sum"), pim=("pim", "sum"),
                                 tg=("game_id", "nunique"))
    gs = gg.groupby("season").agg(sf=("sf", "sum"), ga=("ga", "sum"))
    s = s.join(gs)
    gl = goals.merge(pg[["game_id", "season"]].drop_duplicates(), on="game_id")
    pp = gl.groupby("season").agg(ppg=("pp", "sum"), shg=("sh", "sum"))
    s = s.join(pp).fillna({"ppg": 0, "shg": 0})
    s["xg_sog"] = s.g / s.sog                          # goals per shot on goal
    s["lg_sv"] = 1 - s.ga / s.sf
    s["V"] = (s.g / (2 * s.tg)) / POSS_PER_TEAM_GAME   # goals per possession
    s["pen_cost"] = (s.ppg - s.shg) / s.pim.where(s.pim > 0)   # net goals conceded per penalty minute
    return s


def game_values(pg: pd.DataFrame, gg: pd.DataFrame, goals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Component values per runner-game and per goalie-game (before replacement)."""
    L = league_rates(pg, gg, goals)
    P = pg.copy()
    G = gg.copy()
    xs = P.season.map(L.xg_sog)
    V = P.season.map(L.V)
    gl = goals[goals.game_id.isin(P.game_id)]
    # assist credit, taken out of the scorer's goal
    a1 = gl.dropna(subset=["a1"])
    a2 = gl.dropna(subset=["a2"])
    give = pd.concat([pd.DataFrame({"game_id": a1.game_id, "player": a1.a1.astype("int64"), "c": ASSIST_A1}),
                      pd.DataFrame({"game_id": a2.game_id, "player": a2.a2.astype("int64"), "c": ASSIST_A2})])
    got = give.groupby(["game_id", "player"]).c.sum()
    taken = (gl.a1.notna() * ASSIST_A1 + gl.a2.notna() * ASSIST_A2).groupby([gl.game_id, gl.scorer]).sum()
    taken.index = taken.index.set_names(["game_id", "player"])
    key = pd.MultiIndex.from_frame(P[["game_id", "player"]])
    P["c_assist"] = got.reindex(key).fillna(0).to_numpy()
    tk = taken.reindex(key).fillna(0).to_numpy()
    xg = P.sog * xs
    # a shot on goal spends the possession (unless the shooter's team keeps the rebound), so it is credited its
    # expected goals minus the possession value it uses up
    P["c_shoot"] = xg - SHOT_COST * V * P.sog - tk * (xg / P.g.where(P.g > 0)).clip(upper=1).fillna(0)
    P["c_finish"] = SHOOTER_SHARE * (P.g - xg) - tk * (1 - (xg / P.g.where(P.g > 0)).clip(upper=1).fillna(0))
    P["c_lb"] = LB_SHARE * V * P.lb
    P["c_cto"] = CTO_SHARE * V * P.cto
    P["c_to"] = -TO_SHARE * V * P.to
    P["c_blk"] = BLK_VALUE * P.blk.fillna(0)
    fol = (P.foa - P.fow).clip(lower=0)
    P["c_fo"] = FO_SHARE * V * (P.fow - fol)
    P["c_pen"] = -P.season.map(L.pen_cost).fillna(0) * P.pim
    # goalie: half of goals saved above average; a quarter of that half to the dressed defence
    lg_sv = G.season.map(L.lg_sv)
    gsaa = G.sf * (1 - lg_sv) - G.ga
    half = (1 - SHOOTER_SHARE) * gsaa
    G["c_goalie"] = half * (1 - SAVE_DEF_SHARE)
    moved = (half * SAVE_DEF_SHARE).groupby([G.game_id, G.team]).sum()
    isdef = P.pos.isin(["D", "T"])
    ndef = isdef.groupby([P.game_id, P.team]).transform("sum")
    mv = moved.reindex(pd.MultiIndex.from_frame(P[["game_id", "team"]])).fillna(0).to_numpy()
    P["c_def"] = np.where(isdef, mv / ndef.where(ndef > 0, 1), 0.0)
    P["c_goalie"] = 0.0
    comps = list(COMPONENTS)
    P["value"] = P[comps].sum(axis=1)
    for c in comps:
        if c not in G:
            G[c] = 0.0
    G["value"] = G[comps].sum(axis=1)
    return P, G


def season_board(P: pd.DataFrame, G: pd.DataFrame, min_goalie_min: float = 0) -> pd.DataFrame:
    """Per player-season: games, value per game, components per game, replacement and GAR."""
    comps = list(COMPONENTS)
    r = P.groupby(["season", "player"]).agg(team=("team", lambda s: "/".join(dict.fromkeys(s))),
                                            pos=("pos", lambda s: s.mode().iat[0]), gp=("game_id", "nunique"),
                                            **{c: (c, "sum") for c in comps + ["value"]}).reset_index()
    G = G.copy()
    G["start"] = G.sec >= 1800
    g = G.groupby(["season", "player"]).agg(team=("team", lambda s: "/".join(dict.fromkeys(s))),
                                            gp=("start", "sum"), apps=("game_id", "nunique"),
                                            **{c: (c, "sum") for c in comps + ["value"]}).reset_index()
    g["pos"] = "G"
    g["gp"] = g.gp.where(g.gp > 0, 1)       # goalies: value per start (relief appearances fold in)
    b = pd.concat([r, g], ignore_index=True)
    for c in comps + ["value"]:
        b[c] = b[c] / b.gp
    b = b.rename(columns={"value": "value_g"})
    # replacement: 20th pct of regulars at the position, pooled over this season and the two before
    lvl = {}
    for (pos, s) in b[["pos", "season"]].drop_duplicates().itertuples(index=False):
        pool = b[(b.pos == pos) & b.season.between(s - REPLACEMENT_SEASONS + 1, s) & (b.gp >= MIN_GAMES_REG)]
        if len(pool) < 5:
            pool = b[(b.pos == pos) & b.season.between(s - REPLACEMENT_SEASONS + 1, s)]
        lvl[(pos, s)] = pool.value_g.quantile(REPLACEMENT_PCTL) if len(pool) else 0.0
    b["replacement"] = [lvl[(p, s)] for p, s in zip(b.pos, b.season)]
    b["gar_g"] = b.value_g - b.replacement
    b["gar"] = b.gar_g * b.gp
    return b


def career_board(b: pd.DataFrame) -> pd.DataFrame:
    w = b.assign(w_val=b.gar_g * b.gp, w_v=b.value_g * b.gp)
    c = w.groupby("player").agg(pos=("pos", lambda s: s.mode().iat[0]), seasons=("season", "nunique"),
                                first=("season", "min"), last=("season", "max"), gp=("gp", "sum"),
                                gar=("w_val", "sum"), v=("w_v", "sum")).reset_index()
    c["gar_g"] = c.gar / c.gp
    c["value_g"] = c.v / c.gp
    return c.drop(columns="v")
