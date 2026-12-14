"""Final pre-game projections (with the saved overrides) and prop grading.

snapshot()  -- run by the freeze workflow every 30 minutes on game days. Re-projects every game starting in the next
               `window_h` hours with the CURRENT overrides (the shared gist when the secrets are set, else the local
               file) and saves it to data/prematch/. Each run overwrites the game's file until the game starts, so the
               file left at puck drop is the final pre-game projection. Never touched once the game has started.
grade()     -- joins those final projections to box scores. Every prop priced (each stat's balanced oX.5 line and every
               X+ rung) becomes one row: model probability of the over, the true price, the result.

    data/prematch/{nll_id}_game.parquet   game markets at the final save
    data/prematch/{nll_id}.parquet        player / goalie means + ladders at the final save
    data/prematch/history/{nll_id}.parquet  every save (compact: markets, goalies, lineups, overrides, top players),
                                          for the Game page's Line history
    data/lake/graded_games.parquet        final pre-game game projections + results
    data/lake/graded_props.parquet        one row per player-stat (means, ladder rungs as columns; the backtest layout)
    data/lake/graded_lines.parquet        one row per priced prop (player, stat, line, p_over, actual, over)

    python -m nll.grading snapshot [hours]   # save final projections (default 4h window)
    python -m nll.grading grade
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import LAKE, PREMATCH

HISTORY = Path(os.environ.get("NLL_HISTORY_DIR", PREMATCH / "history"))
TOP_N = 30          # players whose means are kept in each history row

# runner stats graded as props (goalie: saves, goals against)
RUNNER = ["pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow"]
GOALIE = ["sv", "ga"]
LADDERS = {"pts": (3, 5, 7), "g": (1, 2, 3, 4), "a": (2, 3, 4), "sog": (5, 8, 10), "lb": (4, 6),
           "fow": (8, 10, 12, 14)}   # backtest layout


def _lad(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return list(v) if v is not None and hasattr(v, "__len__") else None


def _overrides() -> tuple[dict, str]:
    """The overrides the app is using right now: the shared gist if configured, else the local file."""
    from . import store
    try:
        return store.load() or {}, store.backend()
    except Exception as e:  # noqa: BLE001 - a gist outage must not stop the freeze; fall back to the file
        print("overrides: gist unavailable, using file:", e)
        from .project import load_overrides
        return load_overrides(), "file"


def _team_ov(ov: dict, team: str) -> bool:
    t = (ov.get("teams") or {}).get(team) or {}
    return bool(t.get("scratch") or t.get("add") or t.get("goalie") or t.get("att") or t.get("def"))


def snapshot(window_h: float = 4.0, now: pd.Timestamp | None = None) -> int:
    from . import project
    now = now or pd.Timestamp.now(tz="UTC")
    T = project.load()
    s = T["schedule"]
    st_ = pd.to_datetime(s.start_utc, errors="coerce", utc=True)
    up = s[(s.status != "COMP") & (st_ > now) & (st_ <= now + pd.Timedelta(hours=window_h))].copy()
    if up.empty:
        print("snapshot: no games starting in the next", window_h, "hours")
        return 0
    ov, src = _overrides()
    ctx = project.Context(T, pd.Timestamp(now.tz_convert("America/New_York").date()))
    for r in up.itertuples():
        start = pd.Timestamp(r.start_utc)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        g = ctx.game(r.home, r.away, ov, game_id=r.nll_id)
        mk = g["markets"]
        meta = dict(frozen_at=now.isoformat(), minutes_before=round((start - now).total_seconds() / 60),
                    overrides_from=src, ov_home=_team_ov(ov, r.home), ov_away=_team_ov(ov, r.away))
        G = pd.DataFrame([dict(nll_id=r.nll_id, date=r.date, start_utc=r.start_utc, home=r.home, away=r.away,
                               xg_home=g["mu_h"], xg_away=g["mu_a"], p_home=mk["p_home"], p_ot=mk["p_ot"],
                               exp_total=mk["exp_total"], exp_margin=mk["exp_margin"], total_line=mk["total"],
                               p_over=mk["p_over"], spread=mk["spread"], fav_home=mk["fav_home"],
                               p_fav_cover=mk["p_fav_cover"], home_source=g["lineups"][r.home]["source"],
                               away_source=g["lineups"][r.away]["source"],
                               home_goalie=g["lineups"][r.home]["goalie_name"],
                               away_goalie=g["lineups"][r.away]["goalie_name"], **meta)])
        P = g["players"].copy()
        for c in [c for c in P.columns if c.endswith("_lad")]:
            P[c] = P[c].map(lambda x: json.dumps(x) if isinstance(x, list) else None)
        pov = {str(k) for k in (ov.get("players") or {})} | {str(k) for k in (ov.get("goalie_sv") or {})}
        P = P.assign(nll_id=r.nll_id, date=r.date, player_ov=P.player.astype(str).isin(pov), **meta)
        G.to_parquet(PREMATCH / f"{r.nll_id}_game.parquet")
        P.to_parquet(PREMATCH / f"{r.nll_id}.parquet")
        append_history(r.nll_id, now, meta["minutes_before"], g, ov, r.home, r.away, src)
        print(f"snapshot: {r.away} @ {r.home} saved {meta['minutes_before']} min before start (overrides: {src})")
    return len(up)


def _ov_summary(ov: dict, home: str, away: str, players: set) -> dict:
    """The saved overrides that touch this game, compact and JSON-able."""
    out = {}
    for t in (home, away):
        tv = (ov.get("teams") or {}).get(t) or {}
        sv = ((ov.get("season") or {}).get("team") or {}).get(t) or {}
        d = {k: tv[k] for k in ("scratch", "add", "goalie", "att", "def", "pos") if tv.get(k)}
        d |= {f"season_{k}": sv[k] for k in ("att", "def") if sv.get(k)}
        if d:
            out[t] = d
    pl = {k: v for k, v in (ov.get("players") or {}).items() if int(k) in players}
    gs = {k: v for k, v in (ov.get("goalie_sv") or {}).items() if int(k) in players}
    if pl:
        out["players"] = pl
    if gs:
        out["goalie_sv"] = gs
    return out


def history_row(g: dict, ov: dict, home: str, away: str, taken_at, minutes_before, src: str = "") -> dict:
    mk = g["markets"]
    P = g["players"]
    run = P[P.Pos != "G"]
    top = run.nlargest(TOP_N, "pts")
    return dict(taken_at=pd.Timestamp(taken_at).isoformat(), minutes_before=minutes_before, overrides_from=src,
                xg_home=float(g["mu_h"]), xg_away=float(g["mu_a"]), p_home=float(mk["p_home"]), spread=float(mk["spread"]),
                fav_home=bool(mk["fav_home"]), p_fav_cover=float(mk["p_fav_cover"]), total=float(mk["total"]),
                p_over=float(mk["p_over"]), exp_total=float(mk["exp_total"]),
                home_goalie=int(g["lineups"][home]["goalie"] or -1), away_goalie=int(g["lineups"][away]["goalie"] or -1),
                home_goalie_name=g["lineups"][home]["goalie_name"], away_goalie_name=g["lineups"][away]["goalie_name"],
                home_ids=json.dumps(sorted(int(p) for p in run[run.Team == home].player)),
                away_ids=json.dumps(sorted(int(p) for p in run[run.Team == away].player)),
                names=json.dumps({int(p): n for p, n in zip(P.player, P.Player)}),
                overrides=json.dumps(_ov_summary(ov, home, away, set(int(x) for x in P.player)), sort_keys=True),
                top=json.dumps({int(r.player): [round(float(r.pts), 2), round(float(r.g), 2), round(float(r.a), 2)]
                                for r in top.itertuples()}))


def append_history(nll_id, taken_at, minutes_before, g: dict, ov: dict, home: str, away: str, src: str = "") -> None:
    """Add this save to the game's line history (the main prematch file is overwritten; this keeps every save)."""
    HISTORY.mkdir(parents=True, exist_ok=True)
    f = HISTORY / f"{nll_id}.parquet"
    row = pd.DataFrame([history_row(g, ov, home, away, taken_at, minutes_before, src)])
    if f.exists():
        old = pd.read_parquet(f)
        row = pd.concat([old, row], ignore_index=True)
    row.to_parquet(f)


def load_history(nll_id) -> pd.DataFrame:
    f = HISTORY / f"{nll_id}.parquet"
    return pd.read_parquet(f).sort_values("taken_at").reset_index(drop=True) if f.exists() else pd.DataFrame()


def _results():
    games = pd.read_parquet(LAKE / "games.parquet").dropna(subset=["nll_id"])
    games = games[games.hg.notna()].copy()
    games["nll_id"] = games.nll_id.astype("int64")
    return games


def grade() -> int:
    gs = sorted(PREMATCH.glob("*_game.parquet"))
    if not gs:
        return 0
    G = pd.concat([pd.read_parquet(p) for p in gs], ignore_index=True)
    G["nll_id"] = G.nll_id.astype("int64")
    games = _results()
    m = G.drop(columns=[c for c in ["game_id", "hg", "ag", "ot", "season", "playoffs"] if c in G]).merge(
        games[["nll_id", "game_id", "season", "playoffs", "hg", "ag", "ot"]], on="nll_id")
    m.to_parquet(LAKE / "graded_games.parquet")
    props = [p for p in PREMATCH.glob("*.parquet") if not p.name.endswith("_game.parquet")]
    if not props or m.empty:
        return len(m)
    P = pd.concat([pd.read_parquet(p) for p in props], ignore_index=True)
    P["nll_id"] = P.nll_id.astype("int64")
    P = P.merge(m[["nll_id", "game_id", "season"]], on="nll_id")
    # wide (backtest layout) for the existing History tab
    W = P.copy()
    for s, ks in LADDERS.items():
        if f"{s}_lad" in W:
            lads = W[f"{s}_lad"].map(_lad)
            for k in ks:
                W[f"{s}_{k}"] = [l[k - 1] if l and k <= len(l) else (0.0 if l is not None else np.nan) for l in lads]
    W.drop(columns=[c for c in W if c.endswith("_lad")]).to_parquet(LAKE / "graded_props.parquet")
    # long: one row per priced line
    pg = pd.read_parquet(LAKE / "player_games.parquet")
    gg = pd.read_parquet(LAKE / "goalie_games.parquet")
    act_r = pg.groupby(["game_id", "player"])[RUNNER].sum()
    act_g = gg.groupby(["game_id", "player"])[GOALIE].sum()
    rows = []
    keep = ["game_id", "season", "date", "nll_id", "player", "Player", "Team", "Opp", "Pos", "minutes_before",
            "player_ov", "ov_home", "ov_away"]
    for r in P.itertuples(index=False):
        d = r._asdict()
        goalie = d.get("Pos") == "G"
        stats, act = (GOALIE, act_g) if goalie else (RUNNER, act_r)
        key = (d["game_id"], d["player"])
        if key not in act.index:
            continue                                  # did not play: props void
        a = act.loc[key]
        base = {k: d.get(k) for k in keep}
        base["team_ov"] = bool(d.get("ov_home") if d.get("Team") == _home(m, d["nll_id"]) else d.get("ov_away"))
        for s in stats:
            lad = _lad(d.get(f"{s}_lad"))
            if not lad or pd.isna(a[s]):
                continue
            mean = d.get(s)
            bal = min(range(len(lad)), key=lambda i: abs(lad[i] - 0.5))
            for k in range(1, len(lad) + 1):
                p = float(lad[k - 1])
                if p < 0.03 or p > 0.97:               # rungs nobody would price
                    continue
                rows.append({**base, "stat": s, "line": k - 0.5, "balanced": k - 1 == bal, "mean": mean, "p_over": p,
                             "actual": float(a[s]), "over": int(a[s] >= k)})
    L = pd.DataFrame(rows)
    if len(L):
        L.drop(columns=["ov_home", "ov_away"]).to_parquet(LAKE / "graded_lines.parquet")
    return len(m)


def _home(m: pd.DataFrame, nll_id) -> str | None:
    h = m.loc[m.nll_id == nll_id, "home"]
    return h.iloc[0] if len(h) else None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "grade"
    if cmd == "snapshot":
        snapshot(float(sys.argv[2]) if len(sys.argv) > 2 else 4.0)
    else:
        print("graded games:", grade())
