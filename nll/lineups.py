"""Projected lineups for upcoming games.

Default = the team's most recent dressed lineup (90.5% of runners carry over game to game; the starting goalie
86%), minus players listed Out / Doubtful on the latest official NLL injury report, refilled from the current
roster (same position, best projected points). Starting goalie = last starter unless he is out.
User overrides (data/overrides/*.json or the app's session overrides) can scratch/add players, set the goalie,
or edit a player's input ratings in real units (shots/game, shooting %, assists/game).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUT_STATUSES = {"out", "doubtful", "suspended", "injured reserve"}
DRESS = 18          # runners + goalies listed (typical game sheet: 16-17 runners, 2 goalies)
RUNNERS = 16


def latest_injuries(inj: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Most recent injury report posted before `asof` (one report covers all teams for the week)."""
    if inj is None or not len(inj):
        return pd.DataFrame(columns=["team", "player_id", "player", "status"])
    i = inj.copy()
    i["posted"] = pd.to_datetime(i.posted)
    i = i[i.posted <= asof + pd.Timedelta(hours=23)]
    if not len(i):
        return i
    last = i[i.posted >= i.posted.max() - pd.Timedelta(days=3)]
    return last[~last.player.str.contains("Bye Week|No Injuries", case=False, na=False)]


def project_lineup(team: str, asof, pg, gg, roster, RR, GR, inj, overrides: dict | None = None) -> dict:
    asof = pd.Timestamp(asof)
    ov = overrides or {}
    hist = pg[(pg.team == team) & (pg.date < asof)]
    last_gid = hist.sort_values("date").game_id.iloc[-1] if len(hist) else None
    last_date = hist.date.max() if len(hist) else None
    base = list(hist[hist.game_id == last_gid].player) if last_gid is not None else []
    gk_ids = set(gg[gg.team == team].player)
    base = [p for p in base if (RR.pos.get(p) if p in RR.index else "T") != "G" and p not in gk_ids]
    ro = roster[roster.team == team]
    ro_ids = set(ro.player.dropna().astype(int))
    li = latest_injuries(inj, asof)
    li = li[li.team == team]
    out_ids = set(li[li.status.str.lower().isin(OUT_STATUSES)].player_id.dropna().astype(int))
    q_ids = set(li[li.status.str.lower().eq("questionable")].player_id.dropna().astype(int))
    scratch = set(ov.get("scratch", []))
    add = [int(p) for p in ov.get("add", [])]
    # players who left the team (traded/released) since their last game: drop if not on current roster
    keep = [p for p in base if p not in out_ids and p not in scratch and (p in ro_ids or not ro_ids)]
    removed = [p for p in base if p not in keep]
    keep += [p for p in add if p not in keep]
    # refill to RUNNERS from roster: same positions as the removed players first, by projected points
    need = RUNNERS - len(keep)
    pool = ro[(ro.pos != "G") & ~ro.player.isin(keep) & ~ro.player.isin(out_ids) & ~ro.player.isin(scratch)].copy()
    pool["pts"] = RR.pts.reindex(pool.player).fillna(0).to_numpy()
    pool["pos_r"] = pool.pos.fillna(pd.Series(RR.pos.reindex(pool.player).fillna("T").to_numpy(), index=pool.index))
    filled = []
    want = [RR.pos.get(p, "T") for p in removed] if removed else []
    for pos in want:
        if need <= 0:
            break
        c = pool[(pool.pos_r == pos) & ~pool.player.isin(filled)].sort_values("pts", ascending=False)
        if len(c):
            filled.append(int(c.player.iat[0]))
            need -= 1
    if need > 0:
        c = pool[~pool.player.isin(filled)].sort_values("pts", ascending=False)
        filled += [int(p) for p in c.player.head(need)]
    runners = keep + filled
    if len(runners) > RUNNERS + 1 and not add:          # players the user added always dress
        runners = runners[:RUNNERS + 1]
    # goalie
    gh = gg[(gg.team == team) & (gg.date < asof)].sort_values(["date", "sec"])
    starters = gh.drop_duplicates("game_id", keep="last")
    goalie = ov.get("goalie")
    if goalie is None:
        for g in starters.player.iloc[::-1]:
            if g not in out_ids and (g in ro_ids or not ro_ids):
                goalie = int(g)
                break
    if goalie is None:
        rg = ro[ro.pos == "G"].player.dropna()
        goalie = int(rg.iat[0]) if len(rg) else None
    return dict(team=team, runners=runners, goalie=goalie, last_game=last_gid, last_date=last_date,
                removed=removed, filled=filled, out=sorted(out_ids), questionable=sorted(q_ids & set(runners)),
                injuries=li[["player", "status"]].to_dict("records"))
