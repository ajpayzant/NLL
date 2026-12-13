"""Build projections for upcoming games + season simulation -> data/lake/proj_*.parquet.

    python -m nll.project            # as of today
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import lineups as LU
from . import model as M
from . import ratings as R
from .paths import CURRENT_SEASON, LAKE, OVERRIDES

PROP_LINES = dict(g=[1, 2, 3, 4, 5], a=[1, 2, 3, 4, 5, 6], pts=[2, 3, 4, 5, 6, 7, 8, 9], sog=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12], lb=[3, 4, 5, 6, 7, 8])


def load():
    t = {k: pd.read_parquet(LAKE / f"{k}.parquet") for k in
         ["games", "player_games", "goalie_games", "players", "rosters", "injuries", "schedule"]}
    return t


def load_overrides() -> dict:
    p = OVERRIDES / "overrides.json"
    return json.loads(p.read_text()) if p.exists() else {}


def apply_player_overrides(r: pd.DataFrame, ov: dict) -> pd.DataFrame:
    """ov = {player_id: {"sog": 9.0, "shp": 0.22, "a": 3.1, "lb": ...}} in real units."""
    r = r.copy()
    for pid, d in (ov or {}).items():
        pid = int(pid)
        if pid not in r.index:
            continue
        for k, v in d.items():
            if k in r.columns and v is not None:
                r.loc[pid, k] = float(v)
        r.loc[pid, "g"] = r.loc[pid, "sog"] * r.loc[pid, "shp"]
        r.loc[pid, "pts"] = r.loc[pid, "g"] + r.loc[pid, "a"]
    return r


class Context:
    """Ratings as of a date; reused across all games that day (the app builds one per refresh)."""

    def __init__(self, T, asof, P: R.Params | None = None):
        self.T = T
        self.asof = pd.Timestamp(asof).normalize()
        self.P = P or R.Params(**_tuned())
        pg, gg = T["player_games"], T["goalie_games"]
        self.pri = R.position_priors(pg[pg.date < self.asof])
        self.RR = R.runners(pg, self.asof, self.P, self.pri)
        self.GR, self.lg = R.goalies(gg, self.asof, self.P)
        self.TR = R.teams(R.team_games(T["games"], pg), self.asof, self.P)
        names = T["players"].set_index("player").name
        self.names = names
        self.pos = T["players"].set_index("player").pos
        # league mean lineup goal rate (16 runners) for scaling
        cur = pg[(pg.date < self.asof) & (pg.date >= self.asof - pd.Timedelta(days=400))]
        lineup_g = []
        for (gid, team), d in cur.groupby(["game_id", "team"]):
            lineup_g.append(self.RR.g.reindex(d.player).fillna(self.pri.g.get("T", 0.3) * self.P.prior_scale).sum())
        self.lineup_mean = float(np.mean(lineup_g)) if lineup_g else 11.0
        self.C = M.coef()

    def runner_table(self, ids) -> pd.DataFrame:
        rows = []
        for p in ids:
            if p in self.RR.index:
                rows.append(self.RR.loc[p])
            else:
                pos = self.pos.get(p) if isinstance(self.pos.get(p), str) else "T"
                rows.append(R.new_runner(pos if pos != "G" else "T", self.pri, self.P).rename(p))
        r = pd.DataFrame(rows)
        r.index = list(ids)
        r["name"] = self.names.reindex(r.index).fillna("?").to_numpy()
        r["pos"] = [self.pos.get(p) if isinstance(self.pos.get(p), str) else r.pos.get(p, "T") for p in r.index]
        return r

    def side(self, lu: dict, ov: dict) -> M.TeamSide:
        r = apply_player_overrides(self.runner_table(lu["runners"]), ov.get("players", {}))
        g = lu["goalie"]
        sv = ov.get("goalie_sv", {}).get(str(g)) if g is not None else None
        sv = float(sv) if sv is not None else float(self.GR.sv.get(g, self.lg - 0.01))
        return M.TeamSide(team=lu["team"], runners=r, goalie=g, goalie_sv=sv, saf=float(self.TR["sa_f"].get(lu["team"], 1.0)))

    def game(self, home: str, away: str, overrides: dict | None = None, n_sims: int = 20000, seed: int = 0):
        ov = overrides or {}
        T = self.T
        lus = {}
        for t in (home, away):
            lus[t] = LU.project_lineup(t, self.asof, T["player_games"], T["goalie_games"],
                                       T["rosters"], self.RR, self.GR, T["injuries"], ov.get("teams", {}).get(t))
        H, A = self.side(lus[home], ov), self.side(lus[away], ov)
        sh, sa = R.team_xg(self.TR, home, away)
        mh = M.expected_goals(sh, H.runners.g.sum(), self.lineup_mean, self.TR["env"], A.goalie_sv, self.lg, A.saf, True, self.C)
        ma = M.expected_goals(sa, A.runners.g.sum(), self.lineup_mean, self.TR["env"], H.goalie_sv, self.lg, H.saf, False, self.C)
        # team-level overrides: expected goals multipliers are NOT used; users edit player/goalie inputs instead
        summ = M.game_summary(mh, ma, self.C)
        props = []
        for S, O, mf, ma_ in [(H, A, mh, ma), (A, H, ma, mh)]:
            sims = M.simulate_players(S, O, mf, ma_, n=n_sims, seed=seed + (0 if S is H else 7), C=self.C)
            for pid, s in sims.items():
                row = dict(player=pid, name=S.runners.name.get(pid), pos=S.runners.pos.get(pid), team=S.team, opp=O.team,
                           r_sog=S.runners.sog.get(pid), r_shp=S.runners.shp.get(pid), r_a=S.runners.a.get(pid))
                for st in ["g", "a", "pts", "sog", "lb"]:
                    row[f"{st}_mean"] = float(s[st].mean())
                    row.update({f"{st}_{k}": v for k, v in M.lines_from_sims(s[st], PROP_LINES[st]).items()})
                props.append(row)
            sv, ga = M.goalie_saves(S, O, ma_, n=n_sims, seed=seed + 3)
            props.append(dict(player=S.goalie, name=self.names.get(S.goalie, "?"), pos="G", team=S.team, opp=O.team,
                              sv_pct=S.goalie_sv, saves_mean=float(sv.mean()), ga_mean=float(ga.mean()),
                              **{f"saves_o{L - 0.5:g}": float((sv >= L).mean()) for L in range(30, 51, 2)}))
        return dict(home=home, away=away, summary=summ, props=pd.DataFrame(props), lineups=lus, sides=(H, A))


def _tuned() -> dict:
    p = LAKE / "params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def season_sim(ctx: Context, n: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remaining regular season: each game's win prob from the game model (current lineups), standings and
    playoff odds (top 8 of the league make the playoffs)."""
    T = ctx.T
    s = T["schedule"]
    s = s[(s.season == CURRENT_SEASON) & (s.phase == "REG")]
    done = s[s.status == "COMP"]
    left = s[s.status != "COMP"]
    teams = sorted(set(s.home) | set(s.away))
    W = {t: 0 for t in teams}
    GF = {t: 0 for t in teams}
    GA = {t: 0 for t in teams}
    for r in done.itertuples():
        W[r.home if r.hg > r.ag else r.away] += 1
        GF[r.home] += r.hg; GA[r.home] += r.ag; GF[r.away] += r.ag; GA[r.away] += r.hg
    cache = {}
    probs = []
    for r in left.itertuples():
        k = (r.home, r.away)
        if k not in cache:
            g = ctx.game(r.home, r.away, n_sims=2000)
            cache[k] = (g["summary"]["p_home"], g["summary"]["xg_home"], g["summary"]["xg_away"])
        probs.append(cache[k])
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(teams)}
    wins = np.tile(np.array([W[t] for t in teams], float), (n, 1))
    gd = np.tile(np.array([GF[t] - GA[t] for t in teams], float), (n, 1))
    for r, (p, xh, xa) in zip(left.itertuples(), probs):
        hw = rng.random(n) < p
        wins[:, idx[r.home]] += hw
        wins[:, idx[r.away]] += ~hw
        m = rng.poisson(xh, n) - rng.poisson(xa, n)
        gd[:, idx[r.home]] += m
        gd[:, idx[r.away]] -= m
    key = wins + gd / 1000 + rng.random(wins.shape) * 1e-6
    rank = (-key).argsort(axis=1).argsort(axis=1) + 1
    gp = {t: ((s.home == t) | (s.away == t)).sum() for t in teams}
    out = pd.DataFrame(dict(team=teams, w_now=[W[t] for t in teams], l_now=[((done.home == t) | (done.away == t)).sum() - W[t] for t in teams],
                            gp=[gp[t] for t in teams], proj_w=wins.mean(0), proj_gd=gd.mean(0), p_playoffs=(rank <= 8).mean(0),
                            p_first=(rank == 1).mean(0), p_top4=(rank <= 4).mean(0), avg_seed=rank.mean(0)))
    out["proj_l"] = out.gp - out.proj_w
    out["rating"] = [ctx.TR["att"].get(t, 0) - ctx.TR["dfn"].get(t, 0) for t in teams]
    games = left[["nll_id", "date", "home", "away"]].copy()
    games["p_home"] = [p for p, _, _ in probs]
    games["xg_home"] = [x for _, x, _ in probs]
    games["xg_away"] = [x for _, _, x in probs]
    return out.sort_values("proj_w", ascending=False), games


def run(asof=None):
    T = load()
    asof = pd.Timestamp(asof or pd.Timestamp.now(tz="America/New_York").date())
    ctx = Context(T, asof)
    ov = load_overrides()
    s = T["schedule"]
    up = s[(s.status != "COMP") & (s.date >= asof)].sort_values("date")
    first_week = up[up.date <= up.date.min() + pd.Timedelta(days=10)] if len(up) else up
    G, Pp, LUr = [], [], []
    for r in first_week.itertuples():
        g = ctx.game(r.home, r.away, ov)
        sm = {k: v for k, v in g["summary"].items() if not k.endswith("_dist")}
        G.append(dict(nll_id=r.nll_id, date=r.date, start_utc=r.start_utc, home=r.home, away=r.away, venue=r.venue, **sm,
                      margin_dist=json.dumps({str(k): v for k, v in g["summary"]["margin_dist"].items()}),
                      total_dist=json.dumps({str(k): v for k, v in g["summary"]["total_dist"].items()})))
        Pp.append(g["props"].assign(nll_id=r.nll_id, date=r.date))
        for t, lu in g["lineups"].items():
            for p in lu["runners"]:
                LUr.append(dict(nll_id=r.nll_id, team=t, player=p, role="runner", added=p in lu["filled"]))
            LUr.append(dict(nll_id=r.nll_id, team=t, player=lu["goalie"], role="goalie", added=False))
    stand, sg = season_sim(ctx)
    T["_proj_schedule"] = sg
    player_season(ctx).to_parquet(LAKE / "proj_player_season.parquet")
    ctx.RR.assign(name=ctx.names.reindex(ctx.RR.index).to_numpy()).to_parquet(LAKE / "ratings_runners.parquet")
    ctx.GR.assign(name=ctx.names.reindex(ctx.GR.index).to_numpy()).to_parquet(LAKE / "ratings_goalies.parquet")
    pd.DataFrame(G).to_parquet(LAKE / "proj_games.parquet")
    pd.concat(Pp, ignore_index=True).to_parquet(LAKE / "proj_props.parquet")
    pd.DataFrame(LUr).to_parquet(LAKE / "proj_lineups.parquet")
    stand.to_parquet(LAKE / "proj_standings.parquet")
    sg.to_parquet(LAKE / "proj_schedule.parquet")
    return G, stand



def player_season(ctx: Context, games_left: pd.DataFrame | None = None) -> pd.DataFrame:
    """Season totals = actual so far + projected rest of season (rate x remaining team games x dress probability).
    Dress probability: 1 if in the team's last lineup and not Out; 0.25 for rostered players outside it; 0 if Out."""
    T = ctx.T
    pg = T["player_games"]
    cur = pg[(pg.season == CURRENT_SEASON) & ~pg.playoffs]
    act = cur.groupby("player").agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"),
                                    sog=("sog", "sum"), lb=("lb", "sum"), team=("team", "last"))
    s = T["schedule"]
    s = s[(s.season == CURRENT_SEASON) & (s.phase == "REG") & (s.status != "COMP")]
    left = {t: int(((s.home == t) | (s.away == t)).sum()) for t in set(s.home) | set(s.away)}
    rows = []
    stand = T.get("_standings")
    for team in sorted(left):
        lu = LU.project_lineup(team, ctx.asof, pg, T["goalie_games"], T["rosters"], ctx.RR, ctx.GR, T["injuries"])
        ro = T["rosters"][(T["rosters"].team == team) & (T["rosters"].pos != "G")].player.dropna().astype(int)
        ids = list(dict.fromkeys(lu["runners"] + list(ro)))
        r = ctx.runner_table(ids)
        # scale player goal rates so the lineup sums to the team's average expected goals in its remaining games
        sch = T.get("_proj_schedule")
        if sch is not None and len(sch):
            xs = pd.concat([sch[sch.home == team].xg_home, sch[sch.away == team].xg_away])
            team_xg = float(xs.mean()) if len(xs) else ctx.TR["env"]
        else:
            team_xg = ctx.TR["env"]
        dressed = r.loc[[p for p in lu["runners"] if p in r.index]]
        k_g = team_xg / max(dressed.g.sum(), 1e-6)
        for pid in ids:
            p_dress = 1.0 if pid in lu["runners"] else (0.0 if pid in lu["out"] else 0.25)
            n = left[team] * p_dress
            x = r.loc[pid]
            a0 = act.loc[pid] if pid in act.index else None
            rows.append(dict(player=pid, name=x["name"], team=team, pos=x.pos, gp_now=int(a0.gp) if a0 is not None else 0,
                             g_now=int(a0.g) if a0 is not None else 0, a_now=int(a0.a) if a0 is not None else 0,
                             pts_now=int(a0.pts) if a0 is not None else 0, games_left=n,
                             g_rate=x.g * k_g, a_rate=x.a * k_g, sog_rate=x.sog, lb_rate=x.lb))
    d = pd.DataFrame(rows)
    d["proj_gp"] = d.gp_now + d.games_left
    d["proj_g"] = d.g_now + d.g_rate * d.games_left
    d["proj_a"] = d.a_now + d.a_rate * d.games_left
    d["proj_pts"] = d.proj_g + d.proj_a
    return d.sort_values("proj_pts", ascending=False)


if __name__ == "__main__":
    G, st = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for g in G:
        print(f"{g['away']} @ {g['home']}  xG {g['xg_away']:.1f}-{g['xg_home']:.1f}  P(home) {g['p_home']:.3f}  total {g['exp_total']:.1f}")
    print(st.round(2).to_string(index=False))
