"""Build the data lake (data/lake/*.parquet) the model and app read.

History comes from the nllstats.com dump (2006+). Completed games it doesn't have yet (usually the latest week)
are filled from parsed nll.com box scores. Every game in both is cross-checked (goals per team must equal the score).

Player key = nllstats root player id. nll.com player ids are mapped to it via games in both sources
(same game, team, jersey number, then surname); nll.com players never seen in nllstats get 90_000_000 + nll.com id.

    python -m nll.lake            # full rebuild (downloads the dump, schedule, rosters, injuries)
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

from . import sources as S
from .paths import CURRENT_SEASON, CURRENT_SEASON_ID, LAKE, NLLCOM, season_id

FIRST_SEASON = 2006
NEW_ID = 90_000_000
# nllstats team id -> code (codes match the official feed for current teams)
TEAM_CODE = {867: "VAN", 868: "SD", 870: "COL", 874: "CGY", 879: "SSK", 880: "PHI", 888: "BUF", 890: "GA",
             891: "NE", 892: "ROC", 896: "TOR", 904: "VAN", 910: "ROC", 911: "NY", 912: "HFX", 913: "PCL",
             914: "ALB", 915: "LV", 917: "OTT", 918: "OSH", 903: "EDM", 902: "POR", 877: "SJ", 906: "WAS",
             878: "MIN", 885: "PHI", 892: "ROC", 893: "BOS", 897: "SYR", 900: "COLM", 894: "ONT", 895: "CHA", 889: "PIT", 886: "NE", 887: "NYS", 881: "NJ", 882: "BAL", 883: "WAS", 884: "DET", 899: "ALB", 893: "BOS", 905: "BOS", 907: "ORL", 908: "NYT", 909: "CHI", 871: "ARI",
             872: "ANA", 876: "NJ", 901: "WAS", 898: "PIT", 873: "OTT", 869: "VRV"}
FEED_FIX = {"SAS": "SSK", "VAS": "VAN", "ORK": "ROC"}
CITY = {"BUFFALO": "BUF", "CALGARY": "CGY", "COLORADO": "COL", "GEORGIA": "GA", "HALIFAX": "HFX",
        "LAS VEGAS": "LV", "OSHAWA": "OSH", "ROCHESTER": "ROC", "SAN DIEGO": "SD", "SASKATCHEWAN": "SSK",
        "TORONTO": "TOR", "VANCOUVER": "VAN", "OTTAWA": "OTT", "PHILADELPHIA": "PHI", "ALBANY": "ALB",
        "PANTHER CITY": "PCL", "NEW YORK": "NY"}
NAME_CODE = {"Buffalo Bandits": "BUF", "Calgary Roughnecks": "CGY", "Colorado Mammoth": "COL", "Georgia Swarm": "GA",
             "Halifax Thunderbirds": "HFX", "Las Vegas Desert Dogs": "LV", "Oshawa FireWolves": "OSH",
             "Rochester Knighthawks": "ROC", "San Diego Seals": "SD", "Saskatchewan Rush": "SSK",
             "Toronto Rock": "TOR", "Vancouver Warriors": "VAN"}
STATS = ["g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim", "ppg", "shg", "fow", "foa"]
GSTATS = ["sec", "sf", "sv", "ga", "win", "loss"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s.replace("-", " ")).strip()


def surname(s: str) -> str:
    p = norm(s).replace(" iii", "").replace(" jr", "").split()
    return p[-1] if p else ""


# ------------------------------------------------------------------------------------------------ history
def history(dump) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = dump["games"]
    g = g[(g.season >= FIRST_SEASON) & ~g.minigame.fillna(False).astype(bool) & g.home_score.notna()].copy()
    games = pd.DataFrame(dict(
        game_id=g.id.astype(int), nll_id=pd.to_numeric(g.filename.str.replace(".txt", "", regex=False), errors="coerce"),
        season=g.season.astype(int), date=pd.to_datetime(g.dt, format="mixed").dt.normalize(),
        playoffs=g.playoffs.astype(bool), round=g.game_type, home=g.home.map(TEAM_CODE), away=g.away.map(TEAM_CODE),
        hg=g.home_score.astype(int), ag=g.away_score.astype(int), ot=g.overtime.fillna(False).astype(bool),
        source="nllstats"))
    gs = dump["game_scoring"]
    gs = gs[gs.game_id.isin(games.game_id)].copy()
    isg = gs.shots_faced.fillna(0) + gs.sec.fillna(0) > 0
    sk = gs[~isg]
    pg = pd.DataFrame(dict(game_id=sk.game_id, team=sk.team_id.map(TEAM_CODE), player=sk.root_player_id,
                           num=sk.jersey, g=sk.goals, a=sk.assists, pts=sk.points, sog=sk.shots_taken, lb=sk.lb,
                           to=sk.turnovers, cto=sk.cto, blk=sk.blocked, pim=sk.pim, ppg=sk.ppg, shg=sk.shg,
                           fow=sk.fow, foa=sk.foa, a1=sk.primary_assists))
    gk = gs[isg]
    gg = pd.DataFrame(dict(game_id=gk.game_id, team=gk.team_id.map(TEAM_CODE), player=gk.root_player_id, num=gk.jersey,
                           sec=gk.sec, sf=gk.shots_faced, sv=gk.sv, ga=gk.ga, win=gk.win, loss=gk.loss,
                           g=gk.goals, a=gk.assists, lb=gk.lb, pim=gk.pim))
    pl = dump["players"]
    pos = np.select([pl.goalie, pl.fwd, pl.transition, pl.defense], ["G", "F", "T", "D"], None)
    players = pd.DataFrame(dict(player=pl.id, name=pl.name, pos_ns=pos, birthdate=pl.birthdate, shoots=pl.shoots,
                                height_in=pl.height_in, weight=pl.weight, draft_year=pl.draft_year,
                                draft_number=pl.draft_number, active=pl.active))
    # goal-by-goal + penalties (scorer ids in the dump are player-season ids -> map to root ids)
    ps2root = dict(zip(gs.player_id, gs.root_player_id))
    team_of = dict(zip(zip(gs.game_id, gs.root_player_id), gs.team_id.map(TEAM_CODE)))
    gl = dump["goals"]
    gl = gl[gl.game_id.isin(games.game_id)].copy()
    for c in ["scorer", "assist1", "assist2"]:
        gl[c] = gl[c].map(ps2root)
    goals = pd.DataFrame(dict(game_id=gl.game_id, q=gl.quarter, time=gl.tm, sec=gl.seconds, scorer=gl.scorer,
                              a1=gl.assist1, a2=gl.assist2, pp=gl.pp, sh=gl.sh, en=gl.en, gw=gl.gw))
    goals["team"] = [team_of.get((g, p)) for g, p in zip(goals.game_id, goals.scorer)]
    pn = dump["penalties"]
    pn = pn[pn.game_id.isin(games.game_id)]
    pens = pd.DataFrame(dict(game_id=pn.game_id, q=pn.quarter, time=pn.tm, player=pn.player_id.map(ps2root),
                             team=pn.team_id.map(TEAM_CODE), minutes=pn.length, severity=pn.severity, type=pn.type))
    return games, pg, gg, players, goals, pens


# ------------------------------------------------------------------------------------------------ nll.com
def nllcom_frames():
    P, G, T = [], [], []
    for p in sorted(NLLCOM.glob("*.json")):
        b = json.loads(p.read_text(encoding="utf8"))
        for r in b["players"]:
            P.append(dict(nll_id=b["nll_id"], **r))
        for r in b["goalies"]:
            G.append(dict(nll_id=b["nll_id"], **r))
        for r in b.get("team", []):
            T.append(dict(nll_id=b["nll_id"], **r))
    P, G, T = pd.DataFrame(P), pd.DataFrame(G), pd.DataFrame(T)
    for c in ["G", "A", "PTS", "PIM", "SOG", "LB", "BLK", "TO", "CTO"]:
        if c in P:
            P[c] = pd.to_numeric(P[c], errors="coerce")
    for c in ["WIN", "LOSS", "GA", "SAVES"]:
        if c in G:
            G[c] = pd.to_numeric(G[c], errors="coerce")
    if len(G):
        G["sec"] = G.MIN.map(lambda s: int(s.split(":")[0]) * 60 + int(s.split(":")[1]) if isinstance(s, str) and ":" in s else 0)
    return P, G, T


def map_players(games, pg, gg, players, P, G) -> dict[int, int]:
    """nll.com pid -> nllstats player id, from games present in both."""
    both = games.dropna(subset=["nll_id"])[["game_id", "nll_id", "home", "away"]].copy()
    both["nll_id"] = both.nll_id.astype("int64")
    ns = pd.concat([pg[["game_id", "team", "player", "num"]], gg[["game_id", "team", "player", "num"]]])
    ns = ns.merge(both, on="game_id").merge(players[["player", "name"]], on="player", how="left")
    ns["side"] = np.where(ns.team == ns.home, "home", "away")
    nc = pd.concat([P[["nll_id", "side", "pid", "name", "num"]], G[["nll_id", "side", "pid", "name", "num"]]])
    nc["num"] = pd.to_numeric(nc.num, errors="coerce")
    ns["num"] = pd.to_numeric(ns.num, errors="coerce")
    m = nc.merge(ns, on=["nll_id", "side", "num"], suffixes=("", "_ns"))
    m = m[m.name.map(surname) == m.name_ns.map(surname)]
    votes = m.groupby(["pid", "player"]).size().reset_index(name="n").sort_values("n", ascending=False)
    mp = dict(votes.drop_duplicates("pid")[["pid", "player"]].to_numpy())
    # name fallback for pids with no shared game (e.g. players whose only games are newer than the dump)
    ns_names = players.assign(k=players.name.map(norm)).drop_duplicates("k", keep=False).set_index("k").player
    for pid, name in nc.drop_duplicates("pid")[["pid", "name"]].to_numpy():
        if pid not in mp and norm(name) in ns_names.index:
            mp[pid] = int(ns_names[norm(name)])
    return {int(k): int(v) for k, v in mp.items()}


def pid_to_player(pid, mp):
    return mp.get(int(pid), NEW_ID + int(pid))


# ------------------------------------------------------------------------------------------------ build
def build(refresh_dump: bool = True, scrape_live: bool = True, verbose: bool = True):
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    dump = S.nllstats_dump(refresh=refresh_dump)
    log("nllstats dump", dump.get("_stamp"))
    games, pg, gg, players, goals, pens = history(dump)

    # official schedule: last 4 seasons (codes, ids, playoff rounds) + current season incl. upcoming games
    sched = []
    for s in range(CURRENT_SEASON - 4, CURRENT_SEASON + 1):
        for ph in ["REG", "PO"]:
            try:
                d = S.schedule(season_id(s), ph)
            except RuntimeError:
                continue
            if len(d):
                sched.append(d.assign(season=s))
    sched = pd.concat(sched, ignore_index=True)
    for c in ["home", "away"]:
        sched[c] = sched[c].replace(FEED_FIX)
    sched["date"] = pd.to_datetime(sched.date).dt.normalize()

    # live fill: completed official games missing from the dump
    have = set(games.nll_id.dropna().astype("int64"))
    todo = sched[(sched.status == "COMP") & ~sched.nll_id.isin(have)]
    if scrape_live:
        for nid in todo.nll_id:
            try:
                S.game_box(int(nid))
            except RuntimeError as e:
                log("  box score failed", nid, e)
    P, G, T = nllcom_frames()
    mp = map_players(games, pg, gg, players, P, G)
    log(f"player map: {len(mp)} nll.com ids mapped")

    add_g, add_p, add_k = [], [], []
    for r in todo.itertuples():
        nid = int(r.nll_id)
        gid = -nid                                   # negative game_id = from nll.com
        add_g.append(dict(game_id=gid, nll_id=nid, season=r.season, date=r.date, playoffs=r.phase == "PO",
                          round=r.round, home=r.home, away=r.away, hg=int(r.hg), ag=int(r.ag),
                          ot=(r.period or 4) > 4, source="nll.com" if (NLLCOM / f"{nid}.json").exists() else "score only"))
        if not (NLLCOM / f"{nid}.json").exists():
            continue
        side_team = {"home": r.home, "away": r.away}
        for x in P[P.nll_id == nid].itertuples():
            add_p.append(dict(game_id=gid, team=side_team[x.side], player=pid_to_player(x.pid, mp), num=x.num,
                              g=x.G, a=x.A, pts=x.PTS, sog=x.SOG, lb=x.LB, to=x.TO, cto=x.CTO, blk=x.BLK, pim=x.PIM))
        for x in G[G.nll_id == nid].itertuples():
            add_k.append(dict(game_id=gid, team=side_team[x.side], player=pid_to_player(x.pid, mp), num=x.num,
                              sec=x.sec, sv=x.SAVES, ga=x.GA, sf=(x.SAVES or 0) + (x.GA or 0), win=x.WIN, loss=x.LOSS))
    if add_g:
        games = pd.concat([games, pd.DataFrame(add_g)], ignore_index=True)
        pg = pd.concat([pg, pd.DataFrame(add_p)], ignore_index=True)
        gg = pd.concat([gg, pd.DataFrame(add_k)], ignore_index=True)
    log(f"live-filled games: {len(add_g)} ({sum(g['source'] == 'nll.com' for g in add_g)} with box scores)")

    # official round codes for recent playoffs
    rnd = sched.set_index("nll_id")["round"]
    games["round"] = games.nll_id.map(rnd).fillna(games["round"])

    # rosters + positions (nll.com current roster, then nllstats, then inferred from stats)
    ro = S.rosters()
    ro["team"] = ro.team_name.map(NAME_CODE)
    last_team = pg.merge(games[["game_id", "date"]], on="game_id").sort_values("date").drop_duplicates("player", keep="last")
    last_team = dict(zip(last_team.player, last_team.team))
    by_name = players.assign(k=players.name.map(norm)).groupby("k").player.apply(list).to_dict()

    def roster_id(pid, name, team):
        if pid and int(pid) in mp:
            return mp[int(pid)]
        cands = by_name.get(norm(name), [])
        if len(cands) > 1:
            same = [c for c in cands if last_team.get(c) == team]
            cands = same or sorted(cands, key=lambda c: -c)[:1]
        if cands:
            mp[int(pid)] = int(cands[0])
            return int(cands[0])
        return NEW_ID + int(pid)
    ro["player"] = [roster_id(p, n, t) for p, n, t in zip(ro.pid, ro.name, ro.team)]
    names = {**dict(zip(players.player, players.name)),
             **{pid_to_player(p, mp): n for p, n in pd.concat([P, G])[["pid", "name"]].drop_duplicates("pid").to_numpy()}}
    players = players.set_index("player")
    extra = [k for k in names if k not in players.index]
    players = pd.concat([players, pd.DataFrame(index=pd.Index(extra, name="player"))])
    players["name"] = pd.Series(names).reindex(players.index).fillna(players.name)
    players["pos_nllcom"] = ro.dropna(subset=["pos"]).drop_duplicates("player").set_index("player").pos.reindex(players.index)
    tot = pg.groupby("player")[["sog", "lb", "g", "a"]].sum()
    inferred = pd.Series(np.where(tot.sog >= 1.0 * tot.lb, "F", np.where(tot.g + tot.a >= 0.12 * tot.lb, "T", "D")), index=tot.index)
    gonly = gg.groupby("player").sec.sum().pipe(lambda s: s[s > 0]).index.difference(tot.index)
    inferred = pd.concat([inferred, pd.Series("G", index=gonly)])
    players["pos"] = players.pos_nllcom.fillna(players.pos_ns).fillna(inferred.reindex(players.index))
    players = players.reset_index()

    ro.to_parquet(LAKE / "rosters.parquet")

    reserve_new = pd.DataFrame()
    # reserve lists: players a team holds the rights to who are NOT on the active roster page
    # (Hold Out, injured reserve, PUP, protected, suspended), from the official transactions log
    try:
        from . import transactions as X
        from .brand import TEAM_NAME
        rs = X.status({v: k for k, v in TEAM_NAME.items()})
        league_year = f"{CURRENT_SEASON - 1}-07-01"            # teams re-file these lists every league year
        rs = rs[rs.list.isin(X.RESERVE) & (rs.date >= league_year)
                & ~rs.player.map(norm).isin(set(ro.name.map(norm)))].copy()
        nm_team = {}
        for pl, nmv in names.items():
            nm_team.setdefault(norm(nmv), []).append(pl)
        def rid(name, team):
            c = nm_team.get(norm(name), [])
            if len(c) > 1:
                c = [x for x in c if last_team.get(x) == team] or sorted(c)[-1:]
            return int(c[0]) if c else None
        rs["player_id"] = [rid(n, t) for n, t in zip(rs.player, rs.team)]
        # no NLL games yet (e.g. a drafted rookie holding out): stable synthetic id so he can still be activated
        import zlib
        rs["player_id"] = [int(p) if pd.notna(p) else 95_000_000 + zlib.crc32(norm(n).encode()) % 4_000_000
                           for p, n in zip(rs.player_id, rs.player)]
        rs = rs.rename(columns={"player": "name", "player_id": "player"})
        reserve_new = rs[rs.player >= 95_000_000]
        rs[["team", "player", "name", "list", "date", "text"]].to_parquet(LAKE / "roster_status.parquet")
        print("reserve lists:", len(rs), "players,", int((rs.player >= 95_000_000).sum()), "without NLL games")
    except Exception as e:  # noqa: BLE001 - the log is a nice-to-have; never block the refresh on it
        print("reserve lists skipped:", type(e).__name__, e)
    inj = S.injury_reports(40)
    inj["team"] = inj.team_city.map(CITY)
    nm = players.assign(k=players.name.map(norm))
    cur = ro.assign(k=ro.name.map(norm))
    key = dict(zip(nm.k, nm.player)) | dict(zip(cur.k, cur.player))
    inj["player_id"] = inj.player.map(lambda s: key.get(norm(s)))
    inj.to_parquet(LAKE / "injuries.parquet")

    # cross-check: player goals per team == score
    chk = pg.groupby(["game_id", "team"]).g.sum().reset_index().merge(games, on="game_id")
    chk["score"] = np.where(chk.team == chk.home, chk.hg, chk.ag)
    bad = chk[chk.g != chk.score]
    log(f"cross-check: {len(bad)} team-games where player goals != score (of {len(chk)})")

    pg = pg.merge(games[["game_id", "season", "date", "playoffs"]], on="game_id")
    gg = gg.merge(games[["game_id", "season", "date", "playoffs"]], on="game_id")
    pg = pg.merge(players[["player", "pos"]], on="player", how="left")
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    # nll.com-only games: goals from the parsed scoring summary
    extra_goals = []
    for r in add_g:
        p_ = NLLCOM / f"{r['nll_id']}.json"
        if p_.exists():
            b = json.loads(p_.read_text(encoding="utf8"))
            side_team = {"home": r["home"], "away": r["away"]}
            for x in b["goals"]:
                qn = {"First Quarter": 1, "Second Quarter": 2, "Third Quarter": 3, "Fourth Quarter": 4}.get(x["q"], 5)
                extra_goals.append(dict(game_id=r["game_id"], q=qn, time=x["time"], scorer=pid_to_player(x["scorer"], mp) if x["scorer"] else None,
                                        a1=pid_to_player(x["a1"], mp) if x["a1"] else None, a2=pid_to_player(x["a2"], mp) if x["a2"] else None,
                                        pp="PP" in x["tags"], sh="SH" in x["tags"], en="EN" in x["tags"], gw=False,
                                        team=side_team.get(x["team"])))
    if extra_goals:
        goals = pd.concat([goals, pd.DataFrame(extra_goals)], ignore_index=True)
    goals.to_parquet(LAKE / "goals.parquet")
    pens.to_parquet(LAKE / "penalties.parquet")
    # photos for players page
    photo = ro.dropna(subset=["photo"]).drop_duplicates("player").set_index("player").photo
    players["photo"] = players.player.map(photo)
    players["num"] = players.player.map(ro.drop_duplicates("player").set_index("player").num)
    players["height"] = players.player.map(ro.drop_duplicates("player").set_index("player").height)
    players["team_now"] = players.player.map(ro.drop_duplicates("player").set_index("player").team)
    sched.to_parquet(LAKE / "schedule.parquet")
    games.to_parquet(LAKE / "games.parquet")
    pg.to_parquet(LAKE / "player_games.parquet")
    gg.to_parquet(LAKE / "goalie_games.parquet")
    if len(reserve_new):     # holdouts with no NLL games: name + team so they can be shown and activated
        add = reserve_new[~reserve_new.player.isin(players.player)]
        players = pd.concat([players, pd.DataFrame({"player": add.player.astype("int64"), "name": add.name,
                                                    "team_now": add.team})], ignore_index=True)
    # on a current roster but no NLL games yet (rookies, signings): name, position, photo, number, team
    ro_new = ro.dropna(subset=["player"]).drop_duplicates("player")
    ro_new = ro_new[~ro_new.player.isin(players.player)]
    if len(ro_new):
        players = pd.concat([players, pd.DataFrame({
            "player": ro_new.player.astype("int64").to_numpy(), "name": ro_new.name.to_numpy(),
            "pos": ro_new.pos.where(ro_new.pos.isin(["F", "T", "D", "G"])).to_numpy(), "photo": ro_new.photo.to_numpy(),
            "num": ro_new.num.to_numpy(), "height": ro_new.height.to_numpy(), "team_now": ro_new.team.to_numpy()})],
            ignore_index=True)
        log(f"players: {len(ro_new)} rostered players with no NLL games added")
    players.to_parquet(LAKE / "players.parquet")
    pd.DataFrame([dict(built=pd.Timestamp.now("UTC").isoformat(), nllstats_stamp=dump.get("_stamp"),
                       games=len(games), live_filled=len(add_g), xcheck_bad=len(bad))]).to_parquet(LAKE / "meta.parquet")
    log(f"lake: {len(games)} games, {len(pg)} player-games, {len(gg)} goalie-games, {len(players)} players")
    return games


if __name__ == "__main__":
    build(refresh_dump="--no-refresh" not in sys.argv, scrape_live="--no-scrape" not in sys.argv)
