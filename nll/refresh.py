"""One refresh: rebuild the lake (new results / box scores / rosters / injuries), freeze pre-game projections,
grade finished games, rebuild projections.

    python -m nll.refresh               # what the GitHub Action runs
    python -m nll.refresh --no-dump     # skip re-downloading the nllstats dump
"""
from __future__ import annotations

import sys

import pandas as pd

from . import lake, project
from .paths import LAKE, PREMATCH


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
    for r in G.itertuples():
        st = pd.Timestamp(r.start_utc) if r.start_utc else None
        if st is None or st.tzinfo is None:
            st = pd.Timestamp(str(r.start_utc)).tz_localize("UTC") if r.start_utc else None
        if st is None or not (now < st <= now + pd.Timedelta(hours=30)):
            continue
        out = PREMATCH / f"{r.nll_id}.parquet"
        G[G.nll_id == r.nll_id].assign(frozen_at=now.isoformat()).to_parquet(PREMATCH / f"{r.nll_id}_game.parquet")
        P[P.nll_id == r.nll_id].assign(frozen_at=now.isoformat()).to_parquet(out)
        n += 1
    return n


def grade():
    """Join frozen pre-game projections to results -> data/lake/graded_games.parquet, graded_props.parquet."""
    gs = sorted(PREMATCH.glob("*_game.parquet"))
    if not gs:
        return
    G = pd.concat([pd.read_parquet(p) for p in gs], ignore_index=True)
    games = pd.read_parquet(LAKE / "games.parquet").dropna(subset=["nll_id"])
    games["nll_id"] = games.nll_id.astype("int64")
    m = G.merge(games[["nll_id", "game_id", "hg", "ag", "ot"]], on="nll_id")
    m.to_parquet(LAKE / "graded_games.parquet")
    P = pd.concat([pd.read_parquet(p) for p in PREMATCH.glob("*.parquet") if not p.name.endswith("_game.parquet")], ignore_index=True)
    pg = pd.read_parquet(LAKE / "player_games.parquet")
    gg = pd.read_parquet(LAKE / "goalie_games.parquet")
    P = P.merge(m[["nll_id", "game_id"]], on="nll_id")
    sk = P[P.pos != "G"].merge(pg[["game_id", "player", "g", "a", "pts", "sog", "lb"]], on=["game_id", "player"], how="left")
    gk = P[P.pos == "G"].merge(gg[["game_id", "player", "sv", "ga"]], on=["game_id", "player"], how="left")
    pd.concat([sk, gk], ignore_index=True).to_parquet(LAKE / "graded_props.parquet")


def main(argv):
    lake.build(refresh_dump="--no-dump" not in argv)
    grade()
    project.run()
    n = freeze_prematch()
    print("frozen pre-game projections:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
