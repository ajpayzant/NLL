"""Checks for the Analytics app's GAR rating (analytics/ratings.py), 2016 on.

A. Accounting: team value difference vs real goal margin, per game (slope 1 = value is worth its face).
B. Repeatability: odd vs even games within a season (split-half r) and season to season (YoY r), runners.
C. Board sanity: average GAR by position, top 10 of the latest full season.

    python research/analytics_rating_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import ratings as R  # noqa: E402

L = ROOT / "data" / "lake"
pg = pd.read_parquet(L / "player_games.parquet")
pg = pg[(pg.season >= 2016) & (pg.pos != "G")]
gg = pd.read_parquet(L / "goalie_games.parquet")
gg = gg[gg.season >= 2016]
goals = pd.read_parquet(L / "goals.parquet")
games = pd.read_parquet(L / "games.parquet")
P, G = R.game_values(pg, gg, goals)
comps = list(R.COMPONENTS)

t = P.groupby(["game_id", "team"])[comps].sum().add(G.groupby(["game_id", "team"])[comps].sum(), fill_value=0)
t["v"] = t[comps].sum(axis=1)
t = t.reset_index()
sc = pd.concat([pd.DataFrame({"game_id": games.game_id, "team": games.home, "m": games.hg - games.ag}),
                pd.DataFrame({"game_id": games.game_id, "team": games.away, "m": games.ag - games.hg})])
t = t.merge(sc, on=["game_id", "team"])
o = t.rename(columns={"team": "opp", "v": "vo", **{c: c + "_o" for c in comps}}).drop(columns="m")
d = t.merge(o, on="game_id")
d = d[d.team != d.opp]
x = d.v - d.vo
print("A. accounting: slope %.3f  corr %.3f  (n=%d team-games)" % (np.polyfit(x, d.m, 1)[0], np.corrcoef(x, d.m)[0, 1], len(d)))
X = np.column_stack([np.ones(len(d))] + [d[c] - d[c + "_o"] for c in comps])
b = np.linalg.lstsq(X, d.m, rcond=None)[0]
print("   per-component slope (1 = face value):", {R.COMPONENTS[c]: round(v, 2) for c, v in zip(comps, b[1:])})

P = P.sort_values(["date", "game_id"])
P["half"] = P.groupby(["season", "player"]).cumcount() % 2
h = P.groupby(["season", "player", "half"]).agg(v=("value", "mean"), n=("value", "size")).unstack()
h = h[(h[("n", 0)] >= 5) & (h[("n", 1)] >= 5)]
print("B. split-half r %.3f (n=%d player-seasons)" % (np.corrcoef(h[("v", 0)], h[("v", 1)])[0, 1], len(h)))
bd = R.season_board(P, G)
y = bd[(bd.gp >= 8) & (bd.pos != "G")]
yy = y.merge(y.assign(season=y.season - 1), on=["season", "player"])
print("   year-to-year r %.3f (runners, 8+ games)" % np.corrcoef(yy.gar_g_x, yy.gar_g_y)[0, 1])
for pos in ["F", "T", "D", "G"]:
    z = bd[(bd.gp >= 8) & (bd.pos == pos)]
    zz = z.merge(z.assign(season=z.season - 1), on=["season", "player"])
    print(f"   {pos}: YoY r {np.corrcoef(zz.gar_g_x, zz.gar_g_y)[0, 1]:.2f}  mean GAR/g {z.gar_g.mean():+.2f}  "
          f"top {z.gar_g.max():+.2f}  replacement {z.replacement.mean():+.2f}")
s = 2026
top = bd[(bd.season == s) & (bd.gp >= 10)].sort_values("gar_g", ascending=False).head(12)
nm = pd.read_parquet(L / "players.parquet").set_index("player")["name"]
print(f"C. top 12 of {s} by GAR/g:")
print(top.assign(name=top.player.map(nm))[["name", "team", "pos", "gp", "value_g", "replacement", "gar_g"]].round(2).to_string(index=False))
print("   position count in top 25:", bd[(bd.season == s) & (bd.gp >= 10)].nlargest(25, "gar_g").pos.value_counts().to_dict())
