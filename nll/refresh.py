"""One refresh: rebuild the lake (new results / box scores / rosters / injuries), freeze pre-game projections,
grade finished games, rebuild projections.

    python -m nll.refresh               # what the GitHub Action runs
    python -m nll.refresh --no-dump     # skip re-downloading the nllstats dump
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import lake, project, retro
from .paths import CURRENT_SEASON, LAKE, PREMATCH


def freeze_prematch():
    """Copy current projections of games starting within 30 hours into data/prematch (never overwritten after
    the game starts), so results can be graded against what the model said before the game."""
    g = LAKE / "proj_games.parquet"
    if not g.exists():
        return 0
    G = pd.read_parquet(g)
    P = pd.read_parquet(LAKE / "proj_props.parquet")
    now = pd.Timestamp.now(tz="UTC")
    n = 0
    starts = pd.to_datetime(G.start_utc, errors="coerce", utc=True)
    for r, st in zip(G.itertuples(), starts):
        if pd.isna(st) or not (now < st <= now + pd.Timedelta(hours=30)):
            continue
        out = PREMATCH / f"{r.nll_id}.parquet"
        G[G.nll_id == r.nll_id].assign(frozen_at=now.isoformat()).to_parquet(PREMATCH / f"{r.nll_id}_game.parquet")
        P[P.nll_id == r.nll_id].assign(frozen_at=now.isoformat()).to_parquet(out)
        n += 1
    return n


LADDERS = {"pts": (3, 5, 7), "g": (1, 2, 3, 4), "a": (2, 3, 4), "sog": (5, 8, 10), "lb": (4, 6)}


def _lad(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return list(v) if v is not None and hasattr(v, "__len__") else None


def grade():
    """Join frozen pre-game projections to results -> data/lake/graded_games.parquet, graded_props.parquet.
    Prop ladders are expanded to the same columns as the backtest (pts_3 = P(3+ points))."""
    gs = sorted(PREMATCH.glob("*_game.parquet"))
    if not gs:
        return 0
    G = pd.concat([pd.read_parquet(p) for p in gs], ignore_index=True)
    games = pd.read_parquet(LAKE / "games.parquet").dropna(subset=["nll_id"])
    games = games[games.hg.notna()]
    games["nll_id"] = games.nll_id.astype("int64")
    G["nll_id"] = G.nll_id.astype("int64")
    m = G.drop(columns=[c for c in ["game_id", "hg", "ag", "ot", "season", "playoffs"] if c in G]).merge(
        games[["nll_id", "game_id", "season", "playoffs", "hg", "ag", "ot"]], on="nll_id")
    m.to_parquet(LAKE / "graded_games.parquet")
    props = [p for p in PREMATCH.glob("*.parquet") if not p.name.endswith("_game.parquet")]
    if props:
        P = pd.concat([pd.read_parquet(p) for p in props], ignore_index=True)
        P["nll_id"] = P.nll_id.astype("int64")
        P = P.merge(m[["nll_id", "game_id"]], on="nll_id")
        for s, ks in LADDERS.items():
            if f"{s}_lad" not in P:
                continue
            lads = P[f"{s}_lad"].map(_lad)
            for k in ks:
                P[f"{s}_{k}"] = [l[k - 1] if l and k <= len(l) else (0.0 if l is not None else np.nan) for l in lads]
        P = P.drop(columns=[c for c in P if c.endswith("_lad")])
        P.to_parquet(LAKE / "graded_props.parquet")
    return len(m)


def main(argv):
    lake.build(refresh_dump="--no-dump" not in argv)
    print("graded games:", grade())
    retro.build([CURRENT_SEASON])          # incremental: only games finished since the last run
    project.run()
    n = freeze_prematch()
    print("frozen pre-game projections:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
