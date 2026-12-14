"""Projection engine: ratings as of a date, lineups, game simulation, season simulation.

    python -m nll.project            # precompute upcoming games + season (what the refresh job runs)

Overrides (all optional, JSON-serialisable; the app keeps them per visitor, the refresh job reads
data/overrides/overrides.json):
    players:  {pid: {"sog": 9.0, "shp": 0.22, "a": 3.1, "lb": 5.0, "cto": .., "to": .., "pim": ..}}  # real units
    goalie_sv: {pid: 0.795}
    teams:    {TEAM: {"scratch": [pid], "add": [pid], "goalie": pid, "att": +0.5, "def": -0.3, "pos": {pid: "T"}}}
    season:   {"team": {TEAM: {"att": .., "def": ..}}, "moves": {pid: TEAM}, "games": {pid: n_missed},
               "depth": {TEAM: [pid, ...]}, "pos": {pid: "F"}, "starts": {TEAM: {goalie_pid: share}}}
Team strength (att / def) is stored as goals added to the model's value; the app shows and edits the absolute
goals scored / allowed per game against an average team (Context.team_strength gives the model's value).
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

N_SIMS = 10000
PROP_K = dict(g=6, a=8, pts=11, sog=14, lb=10, cto=4, to=5, pim=4, fow=30)
FO_MIN = 3.0          # projected draws taken per game to count as a faceoff taker (props, Faceoffs view)


def load():
    return {k: pd.read_parquet(LAKE / f"{k}.parquet") for k in
            ["games", "player_games", "goalie_games", "players", "rosters", "injuries", "schedule"]
            + (["roster_status"] if (LAKE / "roster_status.parquet").exists() else [])}


def load_overrides() -> dict:
    """The saved overrides: the shared gist when gist_id / github_token are set (the app and the refresh workflow then
    use the same set), else data/overrides/overrides.json."""
    try:
        from . import store
        if store.backend() == "gist":
            return store.load() or {}
    except Exception as e:  # noqa: BLE001
        print("overrides: gist unavailable, using file:", e)
    p = OVERRIDES / "overrides.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _tuned() -> dict:
    p = LAKE / "params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def apply_player_overrides(r: pd.DataFrame, ov: dict) -> pd.DataFrame:
    if not ov:
        return r
    r = r.copy()
    for pid, d in ov.items():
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
    """Ratings as of the morning of `asof` (only games before it)."""

    def __init__(self, T, asof, P: R.Params | None = None):
        self.T = T
        self.asof = pd.Timestamp(asof).normalize()
        self.P = P or R.Params(**_tuned())
        pg, gg = T["player_games"], T["goalie_games"]
        self.pri = R.position_priors(pg[pg.date < self.asof])
        self.RR = R.runners(pg, self.asof, self.P, self.pri)
        self.GR, self.lg = R.goalies(gg, self.asof, self.P)
        self.TR = R.teams(R.team_games(T["games"], pg), self.asof, self.P)
        pl = T["players"].set_index("player")
        self.names = pl.name
        self.pos = pl.pos
        cur = pg[(pg.date < self.asof) & (pg.date >= self.asof - pd.Timedelta(days=400)) & (pg.pos != "G")]
        fill = self.pri.g.get("T", 0.3) * self.P.prior_scale
        s = cur[["game_id", "team", "player"]].assign(g=self.RR.g.reindex(cur.player).fillna(fill).to_numpy())
        self.lineup_mean = float(s.groupby(["game_id", "team"]).g.sum().mean()) if len(s) else 11.0
        self.C = M.coef()

    # ---------------------------------------------------------------- tables
    def runner_table(self, ids, pos_override: dict | None = None) -> pd.DataFrame:
        """Ratings for these runners. pos_override {pid: F/T/D} sets the position of players with no NLL games
        (e.g. an activated hold-out rookie), which decides their starting rating."""
        po = {int(k): v for k, v in (pos_override or {}).items()}
        rows = []
        for p in ids:
            if p in self.RR.index:
                rows.append(self.RR.loc[p])
            else:
                pos = po.get(p) or (self.pos.get(p) if isinstance(self.pos.get(p), str) else "T")
                rows.append(R.new_runner(pos if pos != "G" else "T", self.pri, self.P).rename(p))
        r = pd.DataFrame(rows)
        r.index = list(ids)
        r["name"] = self.names.reindex(r.index).fillna("?").to_numpy()
        r["pos"] = [po.get(p) or (self.pos.get(p) if isinstance(self.pos.get(p), str) and self.pos.get(p) != "G" else
                    (r.pos.get(p) if isinstance(r.pos.get(p), str) else "T")) for p in r.index]
        return r

    def goalie_sv(self, g, ov: dict | None = None) -> float:
        v = (ov or {}).get("goalie_sv", {}).get(str(g))
        return float(v) if v is not None else float(self.GR.sv.get(g, self.lg - 0.01))

    def team_rating(self, t: str) -> float:
        """Score-rating margin vs an average team, neutral site (goals per game)."""
        return float(self.TR["att"].get(t, 0) - self.TR["dfn"].get(t, 0))

    # ---------------------------------------------------------------- lineups
    def actual_lineup(self, game_id, team) -> dict | None:
        pg, gg = self.T["player_games"], self.T["goalie_games"]
        sk = pg[(pg.game_id == game_id) & (pg.team == team)]
        gk_ids = set(gg[gg.team == team].player) | set(self.pos[self.pos == "G"].index)
        sk = sk[~sk.player.isin(gk_ids) & (sk.pos != "G")]
        if len(sk) < 8:
            return None
        gk = gg[(gg.game_id == game_id) & (gg.team == team)].sort_values("sec", ascending=False)
        return dict(team=team, runners=[int(p) for p in sk.player], goalie=int(gk.player.iat[0]) if len(gk) else None,
                    removed=[], filled=[], out=[], questionable=[], injuries=[], source="actual",
                    last_game=game_id, last_date=None)

    def lineup(self, team, ov: dict | None = None, game_id=None, use_actual=False) -> dict:
        tov = (ov or {}).get("teams", {}).get(team, {})
        if use_actual and game_id is not None:
            lu = self.actual_lineup(game_id, team)
            if lu is not None:
                if tov.get("scratch") or tov.get("add") or tov.get("goalie"):
                    lu["runners"] = [p for p in lu["runners"] if p not in set(tov.get("scratch", []))] + \
                                    [int(p) for p in tov.get("add", []) if int(p) not in lu["runners"]]
                    if tov.get("goalie"):
                        lu["goalie"] = int(tov["goalie"])
                    lu["source"] = "override"
                return lu
        T = self.T
        depth = [int(p) for p in ((ov or {}).get("season", {}).get("depth") or {}).get(team) or []]
        if depth:
            # season depth chart (Teams page) replaces the projected lineup; this game's scratches / adds still apply
            base = LU.project_lineup(team, self.asof, T["player_games"], T["goalie_games"], self._roster(ov), self.RR,
                                     self.GR, T["injuries"], {"goalie": tov.get("goalie")} if tov.get("goalie") else {})
            sc = set(int(p) for p in tov.get("scratch", []))
            run = [p for p in depth if p not in sc] + [int(p) for p in tov.get("add", []) if int(p) not in depth]
            lu = {**base, "runners": run, "removed": [], "filled": [], "source": "override"}
            return lu
        lu = LU.project_lineup(team, self.asof, T["player_games"], T["goalie_games"], self._roster(ov), self.RR, self.GR,
                               T["injuries"], tov)
        lu["source"] = "override" if (tov.get("scratch") or tov.get("add") or tov.get("goalie")) else "last game"
        # reserve-list players (hold out etc.) the user activated for the season: straight into the lineup,
        # replacing the lowest-rated runner at the same position (they're returning regulars, not depth)
        act = [int(p) for p, t in (ov or {}).get("season", {}).get("activate", {}).items() if t == team]
        act = [p for p in act if p not in lu["runners"] and str(p) not in set(map(str, tov.get("scratch", [])))]
        if act:
            rr = self.runner_table(lu["runners"], (ov or {}).get("season", {}).get("pos"))
            for p in act:
                pos = (ov or {}).get("season", {}).get("pos", {}).get(str(p)) or self.pos.get(p)
                pos = pos if isinstance(pos, str) and pos in ("F", "T", "D") else "F"
                same = rr[(rr.pos == pos) & (~rr.index.isin(act))]
                if len(lu["runners"]) >= LU.RUNNERS and len(same):
                    out = same.pts.idxmin()
                    lu["runners"] = [x for x in lu["runners"] if x != out]
                    rr = rr.drop(index=out)
                lu["runners"].append(p)
            lu["source"] = "override"
        return lu

    def _roster(self, ov):
        ro = self.T["rosters"]
        moves = (ov or {}).get("season", {}).get("moves", {})
        if moves:
            ro = ro.copy()
            for pid, to in moves.items():
                pid = int(pid)
                if (ro.player == pid).any():
                    ro.loc[ro.player == pid, "team"] = to
                else:
                    ro = pd.concat([ro, pd.DataFrame([dict(player=pid, name=self.names.get(pid, "?"), team=to,
                                                           pos=self.pos.get(pid))])], ignore_index=True)
        return ro

    def side(self, lu: dict, ov: dict | None, team_adj: dict | None = None) -> M.TeamSide:
        ov = ov or {}
        t = lu["team"]
        po = {**(ov.get("season", {}).get("pos") or {}), **((ov.get("teams", {}).get(t) or {}).get("pos") or {})}
        r = apply_player_overrides(self.runner_table(lu["runners"], po), ov.get("players", {}))
        g = lu["goalie"]
        adj = dict(att=0.0, defn=0.0)
        s_adj = ov.get("season", {}).get("team", {}).get(t, {})
        g_adj = ov.get("teams", {}).get(t, {})
        if team_adj is not None:                      # explicit (e.g. zeros for the model's own team strength)
            adj["att"], adj["defn"] = float(team_adj.get("att", 0)), float(team_adj.get("def", 0))
        else:
            adj["att"] = float(s_adj.get("att", 0) or 0) + float(g_adj.get("att", 0) or 0)
            adj["defn"] = float(s_adj.get("def", 0) or 0) + float(g_adj.get("def", 0) or 0)
        return M.TeamSide(team=t, runners=r, goalie=g, goalie_sv=self.goalie_sv(g, ov),
                          saf=float(self.TR["sa_f"].get(t, 1.0)), att_adj=adj["att"], def_adj=adj["defn"],
                          source=lu.get("source", "last game"), info=lu)

    # ---------------------------------------------------------------- game
    def xg(self, H: M.TeamSide, A: M.TeamSide, neutral: bool = False) -> tuple[float, float]:
        sh, sa = R.team_xg(self.TR, H.team, A.team)
        if neutral:
            e = self.TR["home"] / 2
            sh, sa = sh - e, sa + e
        mh = M.expected_goals(sh, H.runners.g.sum(), self.lineup_mean, self.TR["env"], A.goalie_sv, self.lg, A.saf,
                              not neutral, self.C)
        ma = M.expected_goals(sa, A.runners.g.sum(), self.lineup_mean, self.TR["env"], H.goalie_sv, self.lg, H.saf,
                              False, self.C)
        mh = max(mh + H.att_adj + A.def_adj, 2.0)
        ma = max(ma + A.att_adj + H.def_adj, 2.0)
        return mh, ma

    def game(self, home, away, overrides: dict | None = None, n_sims: int = N_SIMS, seed: int = 0, game_id=None,
             use_actual: bool = False, neutral: bool = False, keep_draws: bool = False) -> dict:
        ov = overrides or {}
        lh, la = self.lineup(home, ov, game_id, use_actual), self.lineup(away, ov, game_id, use_actual)
        H, A = self.side(lh, ov), self.side(la, ov)
        mh, ma = self.xg(H, A, neutral)
        sim = M.simulate_game(H, A, mh, ma, n=n_sims, seed=seed, C=self.C)
        return summarize(self, H, A, sim, keep_draws=keep_draws)

    # ---------------------------------------------------------------- team strength (absolute, for the editors)
    def league_teams(self) -> list[str]:
        s = self.T["schedule"]
        s = s[s.season == CURRENT_SEASON]
        return sorted(set(s.home) | set(s.away)) or sorted(self.T["rosters"].team.dropna().unique())

    def _plain_sides(self) -> dict:
        if not hasattr(self, "_ps"):
            self._ps = {t: self.side(self.lineup(t, {}), {}, team_adj={}) for t in self.league_teams()}
        return self._ps

    def team_strength(self, team: str, ov: dict | None = None, include: str = "none") -> tuple[float, float]:
        """Goals scored and allowed per game against the league's other teams (each with the model's lineup, no
        adjustments), neutral floor, with this team's lineup under `ov`. include: which of this team's strength
        adjustments are added: 'none' (the model's value), 'season', or 'all' (season + this game's)."""
        ov = ov or {}
        sa = ov.get("season", {}).get("team", {}).get(team, {}) or {}
        ga = ov.get("teams", {}).get(team, {}) or {}
        att = dfn = 0.0
        if include in ("season", "all"):
            att += float(sa.get("att", 0) or 0)
            dfn += float(sa.get("def", 0) or 0)
        if include == "all":
            att += float(ga.get("att", 0) or 0)
            dfn += float(ga.get("def", 0) or 0)
        me = self.side(self.lineup(team, ov), ov, team_adj={"att": att, "def": dfn})
        opp = [S for t, S in self._plain_sides().items() if t != team]
        if not opp:
            return float(self.TR["env"]), float(self.TR["env"])
        gf = [self.xg(me, o, neutral=True)[0] for o in opp]
        gaa = [self.xg(o, me, neutral=True)[0] for o in opp]
        return float(np.mean(gf)), float(np.mean(gaa))


def summarize(ctx: Context, H: M.TeamSide, A: M.TeamSide, sim: dict, keep_draws: bool = False) -> dict:
    """Compact, cacheable projection: markets, player means + ladders, goalie means + ladders, and (keep_draws) the
    per-simulation draws in small integer types for same-game parlays and correlations."""
    rows = []
    for S, O in [(H, A), (A, H)]:
        r = S.runners
        for pid in r.index:
            s = sim["players"][pid]
            row = dict(player=int(pid), Player=r.name.get(pid), Team=S.team, Opp=O.team, Pos=r.pos.get(pid),
                       r_sog=float(r.sog.get(pid)), r_shp=float(r.shp.get(pid)), r_a=float(r.a.get(pid)),
                       r_g=float(r.g.get(pid)), gp=float(r.gp.get(pid)) if "gp" in r and pd.notna(r.gp.get(pid)) else 0.0)
            for st in M.SIM_STATS:
                row[st] = float(s[st].mean())
                row[f"{st}_lad"] = M.ladder(s[st], PROP_K[st])
            row["foa"] = float(s["foa"].mean())
            row["fo_pct"] = float(s["fow"].sum() / s["foa"].sum()) if s["foa"].sum() > 0 else np.nan
            row["fo_skill"] = float(r.fo_skill.get(pid)) if "fo_skill" in r and pd.notna(r.fo_skill.get(pid)) else np.nan
            if row["foa"] < FO_MIN:              # not a faceoff taker: no faceoff prop
                row["fow_lad"] = None
            rows.append(row)
        gs = sim["goalies"][S.goalie]
        rows.append(dict(player=int(S.goalie) if S.goalie is not None else -1, Player=ctx.names.get(S.goalie, "?"),
                         Team=S.team, Opp=O.team, Pos="G", sv_pct=S.goalie_sv,
                         sv=float(gs["sv"].mean()), ga=float(gs["ga"].mean()), sf=float(gs["sf"].mean()),
                         sv_lad=M.ladder(gs["sv"], 70), ga_lad=M.ladder(gs["ga"], 25)))
    mk = M.markets(sim["sh"].astype(int), sim["sa"].astype(int), sim["ot"], sim["rh"].astype(int), sim["ra"].astype(int))
    out = dict(home=H.team, away=A.team, mu_h=sim["mu_h"], mu_a=sim["mu_a"], markets=mk,
               sh=sim["sh"], sa=sim["sa"], players=pd.DataFrame(rows),
               team=dict(home=dict(sog=float(sim["team_tot"][H.team]["sog"].mean())),
                         away=dict(sog=float(sim["team_tot"][A.team]["sog"].mean()))),
               lineups={H.team: _lu_info(ctx, H), A.team: _lu_info(ctx, A)})
    if "hq" in sim:
        out["periods"] = M.period_markets(sim, H, A)
    if keep_draws:
        out["draws"] = compact_draws(sim, H, A)
    return out


def compact_draws(sim: dict, H: M.TeamSide, A: M.TeamSide) -> dict:
    """Per-simulation outcomes, memory-light (int8/int16): about 3 MB for a 10,000-sim game."""
    ids = [int(p) for S in (H, A) for p in S.runners.index]
    team = [S.team for S in (H, A) for _ in S.runners.index]
    P = np.stack([np.stack([np.clip(sim["players"][p][s], 0, 127) for s in M.DRAW_STATS]) for S in (H, A)
                  for p in S.runners.index]).astype(np.int8) if ids else np.zeros((0, len(M.DRAW_STATS), len(sim["sh"])), np.int8)
    G = {}
    for S in (H, A):
        g = sim["goalies"][S.goalie]
        G[S.team] = dict(goalie=int(S.goalie) if S.goalie is not None else -1, sv=g["sv"].astype(np.int16),
                         ga=g["ga"].astype(np.int16))
    return dict(ids=ids, team=team, stats=list(M.DRAW_STATS), P=P, goalies=G, home=H.team, away=A.team,
                sh=sim["sh"], sa=sim["sa"], ot=sim["ot"].astype(bool), hq=sim["hq"], aq=sim["aq"],
                first_team=sim["first_team"], last_team=sim["last_team"],
                first_scorer=sim["first_scorer"].astype(np.int32), last_scorer=sim["last_scorer"].astype(np.int32),
                hsog=sim["team_tot"][H.team]["sog"].astype(np.int16), asog=sim["team_tot"][A.team]["sog"].astype(np.int16))


def _lu_info(ctx, S: M.TeamSide) -> dict:
    i = S.info
    nm = ctx.names
    return dict(source=S.source, goalie=S.goalie, goalie_name=nm.get(S.goalie, "?"), goalie_sv=S.goalie_sv,
                removed=[nm.get(p, p) for p in i.get("removed", [])], filled=[nm.get(p, p) for p in i.get("filled", [])],
                injuries=i.get("injuries", []), n=len(S.runners), att_adj=S.att_adj, def_adj=S.def_adj,
                last_date=str(i.get("last_date"))[:10] if i.get("last_date") is not None else None)


# ------------------------------------------------------------------------------------------------ season
PLAYOFF_TEAMS = 8


def season_sim(ctx: Context, ov: dict | None = None, n: int = 10000, seed: int = 0, strength_sd: float | None = None):
    """Remaining regular season + playoffs. Each simulated season draws a team-strength shock (sd in goals of
    margin) because strength forecasts are only loosely right. Default sd = 1.0 x the share of the season left:
    preseason backtest 2014-2026 (research/preseason_backtest.py) put actual wins inside the 10-90% range 79% of
    the time at 1.0 vs 72% at the old flat 0.6, and shrinking it as games are played keeps the mid-season ranges
    as well calibrated as before (84-90% at 25/50/75% played). Playoffs (2024- format): top 8, quarterfinals single
    game at the higher seed (1v8 ...), semifinals best of 3 re-seeded, final best of 3."""
    T = ctx.T
    ov = ov or {}
    s = T["schedule"]
    s = s[(s.season == CURRENT_SEASON) & (s.phase == "REG")]
    asof = ctx.asof
    done = s[(s.status == "COMP") & (pd.to_datetime(s.date) < asof)]
    left = s[~s.nll_id.isin(done.nll_id)].sort_values("date")
    teams = sorted(set(s.home) | set(s.away))
    idx = {t: i for i, t in enumerate(teams)}
    nT = len(teams)
    W0 = np.zeros(nT)
    GD0 = np.zeros(nT)
    for r in done.itertuples():
        W0[idx[r.home if r.hg > r.ag else r.away]] += 1
        GD0[idx[r.home]] += r.hg - r.ag
        GD0[idx[r.away]] += r.ag - r.hg
    # expected goals for every ordered pair from current lineups (incl. overrides) - home and neutral
    sides = {t: ctx.side(ctx.lineup(t, ov), ov) for t in teams}
    split = goalie_split(ctx, ov, sides)
    XG = np.zeros((nT, nT, 2))
    for h in teams:
        for a in teams:
            if h != a:
                # remaining goalie starts split (season override): expected goals mixed over each team's goalies
                for gh, wh in split[h].items():
                    for ga_, wa in split[a].items():
                        Hs = sides[h] if gh == sides[h].goalie else _with_goalie(ctx, sides[h], gh, ov)
                        As = sides[a] if ga_ == sides[a].goalie else _with_goalie(ctx, sides[a], ga_, ov)
                        XG[idx[h], idx[a]] += wh * wa * np.array(ctx.xg(Hs, As))
    if strength_sd is None:
        strength_sd = 1.0 * len(left) / max(len(s), 1)
    rng = np.random.default_rng(seed)
    shock = rng.normal(0, strength_sd / 2, (n, nT))           # half to attack, half to defence
    wins = np.tile(W0, (n, 1))
    gd = np.tile(GD0, (n, 1))
    gp = {t: int(((s.home == t) | (s.away == t)).sum()) for t in teams}
    hi = np.array([idx[x] for x in left.home])
    ai = np.array([idx[x] for x in left.away])
    for k in range(len(left)):
        h, a = hi[k], ai[k]
        mh = np.clip(XG[h, a, 0] + shock[:, h] - shock[:, a], 2, None)
        ma = np.clip(XG[h, a, 1] + shock[:, a] - shock[:, h], 2, None)
        gh, ga_ = rng.poisson(mh), rng.poisson(ma)
        tie = gh == ga_
        hw = np.where(tie, rng.random(n) < ctx.C["ot_home"], gh > ga_)
        wins[:, h] += hw
        wins[:, a] += ~hw
        gd[:, h] += gh - ga_ + (tie & hw) - (tie & ~hw)
        gd[:, a] -= gh - ga_ + (tie & hw) - (tie & ~hw)
    key = wins + gd / 1000 + rng.random(wins.shape) * 1e-6
    order = np.argsort(-key, axis=1)                             # n x nT team indices by seed
    rank = np.empty_like(order)
    rank[np.arange(n)[:, None], order] = np.arange(1, nT + 1)
    # playoffs
    champ = np.zeros(nT); final = np.zeros(nT); semi = np.zeros(nT)

    def p_win(h, a, neutral=False):
        mh = XG[h, a, 0] + shock[:, h] - shock[:, a]
        ma = XG[h, a, 1] + shock[:, a] - shock[:, h]
        return mh, ma

    def play(h, a, rows):
        mh = np.clip(XG[h, a, 0] + shock[rows, h] - shock[rows, a], 2, None)
        ma = np.clip(XG[h, a, 1] + shock[rows, a] - shock[rows, h], 2, None)
        gh, ga_ = rng.poisson(mh), rng.poisson(ma)
        tie = gh == ga_
        return np.where(tie, rng.random(len(rows)) < ctx.C["ot_home"], gh > ga_)

    if nT >= PLAYOFF_TEAMS:
        seeds = order[:, :PLAYOFF_TEAMS]                         # n x 8 team indices
        rows = np.arange(n)

        def game_vec(home_idx, away_idx):
            mh = np.clip(XG[home_idx, away_idx, 0] + shock[rows, home_idx] - shock[rows, away_idx], 2, None)
            ma = np.clip(XG[home_idx, away_idx, 1] + shock[rows, away_idx] - shock[rows, home_idx], 2, None)
            gh, ga_ = rng.poisson(mh), rng.poisson(ma)
            tie = gh == ga_
            return np.where(tie, rng.random(n) < ctx.C["ot_home"], gh > ga_)

        def series(hi_seed, lo_seed, hi_team, lo_team):   # best of 3: games at hi, lo, hi
            w1 = game_vec(hi_team, lo_team)
            w2 = ~game_vec(lo_team, hi_team)
            w3 = game_vec(hi_team, lo_team)
            hi_wins = (w1 & w2) | (w1 & ~w2 & w3) | (~w1 & w2 & w3)
            return np.where(hi_wins, hi_team, lo_team), np.where(hi_wins, hi_seed, lo_seed)

        qf_w, qf_s = [], []
        for a_, b_ in [(0, 7), (1, 6), (2, 5), (3, 4)]:
            ht, lt = seeds[:, a_], seeds[:, b_]
            w = game_vec(ht, lt)
            qf_w.append(np.where(w, ht, lt)); qf_s.append(np.where(w, a_, b_))
        qw, qs = np.stack(qf_w, 1), np.stack(qf_s, 1)
        o = np.argsort(qs, axis=1)                               # re-seed
        qw = np.take_along_axis(qw, o, 1); qs = np.take_along_axis(qs, o, 1)
        for t in range(4):
            np.add.at(semi, qw[:, t], 1)
        f1, fs1 = series(qs[:, 0], qs[:, 3], qw[:, 0], qw[:, 3])
        f2, fs2 = series(qs[:, 1], qs[:, 2], qw[:, 1], qw[:, 2])
        np.add.at(final, f1, 1); np.add.at(final, f2, 1)
        hi_first = fs1 < fs2
        c, _ = series(np.where(hi_first, fs1, fs2), np.where(hi_first, fs2, fs1), np.where(hi_first, f1, f2),
                      np.where(hi_first, f2, f1))
        np.add.at(champ, c, 1)
    out = pd.DataFrame(dict(team=teams, w=W0.astype(int), l=[sum(((done.home == t) | (done.away == t))) - int(W0[idx[t]]) for t in teams],
                            gp=[gp[t] for t in teams], proj_w=wins.mean(0), proj_gd=gd.mean(0),
                            w_p10=np.percentile(wins, 10, axis=0), w_p90=np.percentile(wins, 90, axis=0),
                            playoffs=(rank <= PLAYOFF_TEAMS).mean(0), top4=(rank <= 4).mean(0), first=(rank == 1).mean(0),
                            last=(rank == nT).mean(0), semi=semi / n, final=final / n, champion=champ / n,
                            avg_seed=rank.mean(0)))
    out["proj_l"] = out.gp - out.proj_w
    out["rating"] = [ctx.team_rating(t) + sides[t].att_adj - sides[t].def_adj for t in teams]
    out["xg_for"] = [np.mean([XG[idx[t], j, 0] for j in range(nT) if j != idx[t]] +
                             [XG[j, idx[t], 1] for j in range(nT) if j != idx[t]]) for t in teams]
    out["xg_against"] = [np.mean([XG[idx[t], j, 1] for j in range(nT) if j != idx[t]] +
                                 [XG[j, idx[t], 0] for j in range(nT) if j != idx[t]]) for t in teams]
    wd = pd.DataFrame({t: np.bincount(wins[:, idx[t]].astype(int), minlength=gp[t] + 1)[:gp[t] + 1] / n for t in teams})
    seeds_d = pd.DataFrame({t: np.bincount(rank[:, idx[t]], minlength=nT + 1)[1:] / n for t in teams}).T
    seeds_d.columns = range(1, nT + 1)
    sched = left[["nll_id", "date", "home", "away", "week"]].copy()
    from scipy.stats import skellam
    ph = []
    for h, a in zip(hi, ai):
        mh, ma = XG[h, a]
        ph.append(float(1 - skellam.cdf(0, mh, ma) + skellam.pmf(0, mh, ma) * ctx.C["ot_home"]))
    sched["p_home"] = ph
    sched["xg_home"] = [XG[h, a, 0] for h, a in zip(hi, ai)]
    sched["xg_away"] = [XG[h, a, 1] for h, a in zip(hi, ai)]
    return dict(table=out.sort_values(["proj_w", "proj_gd"], ascending=False).reset_index(drop=True), wins_dist=wd,
                seeds=seeds_d, schedule=sched, sides=sides, XG=XG, teams=teams, n=n)


def goalie_split(ctx: Context, ov: dict, sides: dict) -> dict:
    """{team: {goalie: share of remaining starts}}: the season override if set, else the projected starter."""
    out = {}
    for t, S in sides.items():
        st_ = {int(k): float(v) for k, v in ((ov.get("season", {}).get("starts") or {}).get(t) or {}).items() if float(v) > 0}
        tot = sum(st_.values())
        out[t] = {k: v / tot for k, v in st_.items()} if tot > 0 else {S.goalie: 1.0}
    return out


def _with_goalie(ctx: Context, S: M.TeamSide, g: int, ov: dict) -> M.TeamSide:
    import dataclasses
    return dataclasses.replace(S, goalie=g, goalie_sv=ctx.goalie_sv(g, ov))


def player_season(ctx: Context, sim: dict, ov: dict | None = None) -> pd.DataFrame:
    """Season totals = actual so far + rate x remaining games x dress probability. Team goals scale to the team's
    projected goals in its remaining games (from the season simulation's matchups)."""
    ov = ov or {}
    T = ctx.T
    pg = T["player_games"]
    cur = pg[(pg.season == CURRENT_SEASON) & ~pg.playoffs & (pg.date < ctx.asof)]
    act = cur.groupby("player").agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"),
                                    sog=("sog", "sum"), lb=("lb", "sum"), cto=("cto", "sum"), team=("team", "last"))
    gg = T["goalie_games"]
    gcur = gg[(gg.season == CURRENT_SEASON) & ~gg.playoffs & (gg.date < ctx.asof)]
    gact = gcur.groupby("player").agg(gp=("game_id", "nunique"), sv=("sv", "sum"), ga=("ga", "sum"), sf=("sf", "sum"),
                                      w=("win", "sum"))
    sch = sim["schedule"]
    missed = {int(k): float(v) for k, v in ov.get("season", {}).get("games", {}).items()}
    rows, grows = [], []
    for team in sim["teams"]:
        left = int(((sch.home == team) | (sch.away == team)).sum())
        xs = pd.concat([sch[sch.home == team].xg_home, sch[sch.away == team].xg_away])
        team_xg = float(xs.mean()) if len(xs) else ctx.TR["env"]
        S = sim["sides"][team]
        dressed = list(S.runners.index)
        ro = ctx._roster(ov)
        extra = ro[(ro.team == team) & (ro.pos != "G")].player.dropna().astype(int)
        ids = list(dict.fromkeys(dressed + [p for p in extra if p not in dressed]))
        r = apply_player_overrides(ctx.runner_table(ids, ov.get("season", {}).get("pos")), ov.get("players", {}))
        k_g = team_xg / max(r.loc[dressed].g.sum(), 1e-6)
        out_ids = set(S.info.get("out", []))
        for pid in ids:
            p_dress = 1.0 if pid in dressed else (0.0 if pid in out_ids else 0.15)
            n_left = max(left * p_dress - missed.get(pid, 0), 0)
            x = r.loc[pid]
            a0 = act.loc[pid] if pid in act.index else None
            get = lambda c: float(a0[c]) if a0 is not None else 0.0
            rows.append(dict(player=pid, Player=x["name"], Team=team, Pos=x.pos, gp=get("gp"), g=get("g"), a=get("a"),
                             pts=get("pts"), sog=get("sog"), lb=get("lb"), cto=get("cto"), games_left=n_left,
                             g_rate=x.g * k_g, a_rate=x.a * k_g, sog_rate=x.sog, lb_rate=x.lb, cto_rate=x.cto))
        # goalies: the projected starter takes the remaining starts unless the season split says otherwise
        split = goalie_split(ctx, ov, {team: S})[team]
        xga = float(np.mean([sim["XG"][sim["teams"].index(o), sim["teams"].index(team), 0] for o in sim["teams"] if o != team]))
        for g, share in split.items():
            if g is None:
                continue
            a0 = gact.loc[g] if g in gact.index else None
            sv_rate = float(ctx.goalie_sv(g, ov))
            n_left = max(left * share - missed.get(g, 0), 0)
            sf = xga / max(1 - sv_rate, 0.05)
            grows.append(dict(player=g, Player=ctx.names.get(g, "?"), Team=team, Pos="G", share=share,
                              gp=float(a0.gp) if a0 is not None else 0, sv=float(a0.sv) if a0 is not None else 0,
                              ga=float(a0.ga) if a0 is not None else 0, w=float(a0.w) if a0 is not None else 0,
                              games_left=n_left, sv_rate=sv_rate, proj_sv=(float(a0.sv) if a0 is not None else 0) + n_left * (sf - xga),
                              proj_ga=(float(a0.ga) if a0 is not None else 0) + n_left * xga))
    d = pd.DataFrame(rows)
    d["proj_gp"] = d.gp + d.games_left
    for c in ["g", "a", "sog", "lb", "cto"]:
        d[f"proj_{c}"] = d[c] + d[f"{c}_rate"] * d.games_left
    d["proj_pts"] = d.proj_g + d.proj_a
    return d.sort_values("proj_pts", ascending=False).reset_index(drop=True), pd.DataFrame(grows)


# ------------------------------------------------------------------------------------------------ precompute
def run(asof=None):
    T = load()
    asof = pd.Timestamp(asof or pd.Timestamp.now(tz="America/New_York").date())
    ctx = Context(T, asof)
    ov = load_overrides()
    s = T["schedule"]
    up = s[(s.status != "COMP") & (s.date >= asof)].sort_values("date")
    nxt = up[up.date <= up.date.min() + pd.Timedelta(days=10)] if len(up) else up
    G, Pp = [], []
    for r in nxt.itertuples():
        g = ctx.game(r.home, r.away, ov, game_id=r.nll_id)
        mk = g["markets"]
        G.append(dict(nll_id=r.nll_id, date=r.date, start_utc=r.start_utc, home=r.home, away=r.away, venue=r.venue,
                      xg_home=g["mu_h"], xg_away=g["mu_a"], p_home=mk["p_home"], p_ot=mk["p_ot"],
                      exp_total=mk["exp_total"], exp_margin=mk["exp_margin"], total_line=mk["total"],
                      p_over=mk["p_over"], spread=mk["spread"], fav_home=mk["fav_home"], p_fav_cover=mk["p_fav_cover"],
                      home_goalie=g["lineups"][r.home]["goalie_name"], away_goalie=g["lineups"][r.away]["goalie_name"]))
        P = g["players"].copy()
        for c in [c for c in P.columns if c.endswith("_lad")]:
            P[c] = P[c].map(lambda x: json.dumps(x) if isinstance(x, list) else None)
        Pp.append(P.assign(nll_id=r.nll_id, date=r.date))
    sim = season_sim(ctx, ov)
    ps, gs = player_season(ctx, sim, ov)
    pd.DataFrame(G).to_parquet(LAKE / "proj_games.parquet")
    (pd.concat(Pp, ignore_index=True) if Pp else pd.DataFrame()).to_parquet(LAKE / "proj_props.parquet")
    sim["table"].to_parquet(LAKE / "proj_standings.parquet")
    sim["schedule"].to_parquet(LAKE / "proj_schedule.parquet")
    ps.to_parquet(LAKE / "proj_player_season.parquet")
    gs.to_parquet(LAKE / "proj_goalie_season.parquet")
    ctx.RR.assign(name=ctx.names.reindex(ctx.RR.index).to_numpy()).to_parquet(LAKE / "ratings_runners.parquet")
    ctx.GR.assign(name=ctx.names.reindex(ctx.GR.index).to_numpy()).to_parquet(LAKE / "ratings_goalies.parquet")
    return G, sim["table"]


if __name__ == "__main__":
    G, st = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for g in G:
        print(f"{g['away']} @ {g['home']}  xG {g['xg_away']:.1f}-{g['xg_home']:.1f}  P(home) {g['p_home']:.3f}  total {g['exp_total']:.1f}")
    print(st.round(2).to_string(index=False))
