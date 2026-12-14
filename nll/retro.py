"""Retro projections for finished games: each game projected with only data before its date, twice -
(a) with the lineup that actually dressed and (b) with the lineup the model would have projected that morning
(last game + injury report). Saved to data/lake/retro_games.parquet and retro_players.parquet so the Results
pages load instantly. Frozen live projections (data/prematch) are the strict record; these are the reproducible
backfill (and cover games before freezing started).

    python -m nll.retro 2026 2027      # seasons
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import project as PJ
from .paths import LAKE


def build(seasons, n_sims=4000):
    T = PJ.load()
    g = T["games"]
    g["date"] = pd.to_datetime(g.date)
    g = g[g.season.isin(seasons)].sort_values("date")
    old_g = pd.read_parquet(LAKE / "retro_games.parquet") if (LAKE / "retro_games.parquet").exists() else pd.DataFrame()
    old_p = pd.read_parquet(LAKE / "retro_players.parquet") if (LAKE / "retro_players.parquet").exists() else pd.DataFrame()
    have = set(old_g.game_id) if len(old_g) else set()
    G, P = [], []
    for d, day in g[~g.game_id.isin(have)].groupby("date"):
        ctx = PJ.Context(T, d)
        for r in day.itertuples():
            for mode, use in (("actual", True), ("projected", False)):
                try:
                    pr = ctx.game(r.home, r.away, {}, n_sims=n_sims, game_id=r.game_id, use_actual=use)
                except Exception as e:  # noqa: BLE001
                    print("skip", r.game_id, mode, e)
                    continue
                mk = pr["markets"]
                G.append(dict(game_id=r.game_id, nll_id=r.nll_id, season=r.season, date=d, playoffs=r.playoffs, home=r.home,
                              away=r.away, hg=r.hg, ag=r.ag, ot=r.ot, mode=mode, xg_home=pr["mu_h"], xg_away=pr["mu_a"],
                              p_home=mk["p_home"], p_ot=mk["p_ot"], exp_total=mk["exp_total"], exp_margin=mk["exp_margin"],
                              total_line=mk["total"], p_over=mk["p_over"], spread=mk["spread"], fav_home=mk["fav_home"],
                              p_fav_cover=mk["p_fav_cover"], home_goalie=pr["lineups"][r.home]["goalie_name"],
                              away_goalie=pr["lineups"][r.away]["goalie_name"]))
                p = pr["players"].copy()
                keep = ["player", "Player", "Team", "Opp", "Pos", "pts", "g", "a", "sog", "lb", "cto", "fow", "foa", "sv", "ga"]
                p = p[[c for c in keep if c in p]].copy()
                for s, ks in {"pts": (3, 5, 7), "g": (1, 2, 3, 4), "a": (2, 3, 4), "sog": (5, 8, 10), "lb": (4, 6)}.items():
                    for k in ks:
                        p[f"{s}_{k}"] = [PJ.M.ladder([0])[0] if False else (lad[k - 1] if isinstance(lad, list) and k <= len(lad) else 0.0)
                                         for lad in pr["players"][f"{s}_lad"]] if f"{s}_lad" in pr["players"] else None
                for s in ("pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow", "sv", "ga"):   # balanced oX.5 line + its over price
                    if f"{s}_lad" in pr["players"]:
                        bl = [(PJ.M.balanced_line(l), l[int(PJ.M.balanced_line(l) - .5)]) if isinstance(l, list) and l
                              else (np.nan, np.nan) for l in pr["players"][f"{s}_lad"]]
                        p[f"{s}_line"] = [b[0] for b in bl]
                        p[f"{s}_pline"] = [b[1] for b in bl]
                P.append(p.assign(game_id=r.game_id, mode=mode, date=d))
        print(d.date(), len(day), flush=True)
    if G:
        G = pd.concat([old_g, pd.DataFrame(G)], ignore_index=True)
        P = pd.concat([old_p, pd.concat(P, ignore_index=True)], ignore_index=True)
        G.to_parquet(LAKE / "retro_games.parquet")
        P.to_parquet(LAKE / "retro_players.parquet")
    return G


if __name__ == "__main__":
    build([int(x) for x in sys.argv[1:]] or [2027])
