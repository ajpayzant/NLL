"""Walk-forward feature builder: for each game, ratings as of the game date + the lineup that actually dressed.
Used to fit the blend weights in nll/model.py and to grade calibration.

    python -m nll.backtest 2016 2027   -> data/cache/bt_features.parquet, data/cache/bt_players.parquet
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import ratings as R
from .paths import CACHE, LAKE


def lineup_features(lu_sk, lu_gk, RR, GR, lg, pri, P, team):
    """Lineup strength from player ratings: shots, finishing-weighted goals, assists, starting goalie save %."""
    ids = lu_sk.player.to_numpy()
    rr = RR.reindex(ids)
    miss = rr.sog.isna().to_numpy()
    if miss.any():
        for i in np.where(miss)[0]:
            pos = lu_sk.pos.iat[i] if isinstance(lu_sk.pos.iat[i], str) else "T"
            rr.iloc[i] = R.new_runner(pos, pri, P).reindex(rr.columns)
    st = lu_gk.sort_values("sec", ascending=False).player.head(1) if len(lu_gk) else pd.Series([], dtype=float)
    sv = GR.sv.reindex(st).fillna(lg - 0.01).mean() if len(st) else lg - 0.01
    return dict(sog=rr.sog.sum(), g=rr.g.sum(), a=rr.a.sum(), lb=rr.lb.sum(), sv=sv, n_new=int(miss.sum()))


def build(first=2016, last=2027, P=None):
    if P is None:
        import json
        from .paths import LAKE as _L
        pj = _L / "params.json"
        P = R.Params(**(json.loads(pj.read_text()) if pj.exists() else {}))
    g = pd.read_parquet(LAKE / "games.parquet")
    pg = pd.read_parquet(LAKE / "player_games.parquet")
    gg = pd.read_parquet(LAKE / "goalie_games.parquet")
    tg = R.team_games(g, pg)
    out, pout = [], []
    for d in sorted(g[(g.season >= first) & (g.season <= last)].date.unique()):
        d = pd.Timestamp(d)
        pri = R.position_priors(pg[pg.date < d])
        RR = R.runners(pg, d, P, pri)
        GR, lg = R.goalies(gg, d, P)
        TR = R.teams(tg, d, P)
        for gm in g[g.date == d].itertuples():
            rec = dict(game_id=gm.game_id, season=gm.season, date=d, playoffs=gm.playoffs, home=gm.home, away=gm.away,
                       hg=gm.hg, ag=gm.ag, ot=gm.ot, env=TR["env"], lg_sv=lg, home_edge=TR["home"])
            rec["s_h"], rec["s_a"] = R.team_xg(TR, gm.home, gm.away)
            ok = True
            for side, t, o in [("h", gm.home, gm.away), ("a", gm.away, gm.home)]:
                sk = pg[(pg.game_id == gm.game_id) & (pg.team == t) & (pg.pos != "G")]
                gk = gg[(gg.game_id == gm.game_id) & (gg.team == t)]
                if len(sk) < 10:
                    ok = False
                    break
                f = lineup_features(sk, gk, RR, GR, lg, pri, P, t)
                for k, v in f.items():
                    rec[f"{side}_{k}"] = v
                rec[f"{side}_saf"] = float(TR["sa_f"].get(t, 1.0))
                # per-player projections for the prop backtest
                rr = RR.reindex(sk.player)
                pout.append(pd.DataFrame(dict(game_id=gm.game_id, season=gm.season, team=t, side=side, player=sk.player.to_numpy(),
                                              pos=sk.pos.to_numpy(), r_sog=rr.sog.to_numpy(), r_g=rr.g.to_numpy(), r_a=rr.a.to_numpy(),
                                              r_lb=rr.lb.to_numpy(), r_cto=rr.cto.to_numpy(), r_shp=rr.shp.to_numpy(), n_w=rr.n_w.to_numpy(),
                                              g=sk.g.to_numpy(), a=sk.a.to_numpy(), sog=sk.sog.to_numpy(), lb=sk.lb.to_numpy(), cto=sk.cto.to_numpy())))
            if ok:
                out.append(rec)
    f = pd.DataFrame(out)
    p = pd.concat(pout, ignore_index=True)
    f.to_parquet(CACHE / "bt_features.parquet")
    p.to_parquet(CACHE / "bt_players.parquet")
    return f, p


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:3]] or [2016, 2027]
    f, p = build(*a)
    print(len(f), "games;", len(p), "player rows")
