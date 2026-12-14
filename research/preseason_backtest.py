"""Preseason backtest: how well the season simulation projects wins and the champion before a season starts.

For each past season: ratings use only games before opening night; each team's lineup is its opening-night
lineup (the closest public stand-in for a preseason depth chart; historical rosters aren't kept); the app's own
season_sim (10,000 seasons, strength shocks, current playoff format) plays that season's real schedule.
Compared with what happened and with two baselines: every team .500, and last season's win % carried over.

    python research/preseason_backtest.py [first] [last]
Writes research/results/preseason_backtest.parquet (one row per team-season).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nll import project as PJ  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def champion(g: pd.DataFrame, season: int) -> str | None:
    po = g[(g.season == season) & g.playoffs].sort_values("date")
    if po.empty:
        return None
    r = po.iloc[-1]
    return r.home if r.hg > r.ag else r.away


def run_season(T: dict, season: int, n: int = 10000) -> pd.DataFrame:
    g = T["games"]
    reg = g[(g.season == season) & ~g.playoffs & g.hg.notna()].sort_values("date")
    opener = reg.date.min()
    ctx = PJ.Context(T, opener)
    pg, gg = T["player_games"], T["goalie_games"]
    lus = {}
    for t in sorted(set(reg.home) | set(reg.away)):
        first = reg[(reg.home == t) | (reg.away == t)].iloc[0]
        lu = ctx.actual_lineup(first.game_id, t)
        if lu is None:
            raise RuntimeError(f"no opening lineup for {t} {season}")
        lus[t] = lu
    ctx.lineup = lambda team, ov=None, game_id=None, use_actual=False: dict(lus[team])
    sched = reg.assign(nll_id=reg.game_id, phase="REG", status="SCHED", week=0, season=PJ.CURRENT_SEASON)
    T2 = {**T, "schedule": sched}
    ctx.T = T2
    sim = PJ.season_sim(ctx, {}, n=n, seed=season)
    tb = sim["table"].set_index("team")
    # actuals
    tg = pd.concat([reg.assign(team=reg.home, w=reg.hg > reg.ag), reg.assign(team=reg.away, w=reg.ag > reg.hg)])
    act = tg.groupby("team").agg(gp=("w", "size"), wins=("w", "sum"))
    prev = g[(g.season == season - 1 - (season == 2022)) & ~g.playoffs & g.hg.notna()]
    pt = pd.concat([prev.assign(team=prev.home, w=prev.hg > prev.ag), prev.assign(team=prev.away, w=prev.ag > prev.hg)])
    last_pct = pt.groupby("team").w.mean()
    champ = champion(g, season)
    po = g[(g.season == season) & g.playoffs]
    po_teams = set(po.home) | set(po.away)
    out = pd.DataFrame({"season": season, "team": tb.index, "gp": act.gp.reindex(tb.index).to_numpy(),
                        "actual_w": act.wins.reindex(tb.index).to_numpy(), "proj_w": tb.proj_w.to_numpy(),
                        "w_p10": tb.w_p10.to_numpy(), "w_p90": tb.w_p90.to_numpy(), "p_playoffs": tb.playoffs.to_numpy(),
                        "p_champ": tb.champion.to_numpy(), "rating": tb.rating.to_numpy(),
                        "made_playoffs": [t in po_teams for t in tb.index], "champion": [t == champ for t in tb.index],
                        "last_pct": last_pct.reindex(tb.index).to_numpy()})
    return out


def main(first=2014, last=2026):
    T = PJ.load()
    rows = []
    for s in range(first, last + 1):
        if s in (2020, 2021):      # 2020 cut short by covid, 2021 not played
            continue
        r = run_season(T, s)
        rows.append(r)
        top = r.sort_values("p_champ", ascending=False)
        ch = r[r.champion]
        print(f"{s}: wins MAE {np.abs(r.proj_w - r.actual_w).mean():.2f} | champ {ch.team.iat[0] if len(ch) else '-'} "
              f"p={ch.p_champ.iat[0] if len(ch) else float('nan'):.1%} rank {int((top.p_champ.values > ch.p_champ.iat[0]).sum()) + 1 if len(ch) else '-'}"
              f" of {len(r)} | fav {top.team.iat[0]} {top.p_champ.iat[0]:.0%}", flush=True)
    D = pd.concat(rows, ignore_index=True)
    D.to_parquet(OUT / "preseason_backtest.parquet")
    return D


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(*a)
