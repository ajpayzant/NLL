"""Game Center: scoreboard, scoring by quarter, scoring flow, team stats, player and goalie box scores, scoring
summary and penalties for any game since 2005-06."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from analytics.page import ui
from nll.brand import TEAM_NAME, logo

P.init_page("", "")
g = D.games().sort_values("date", ascending=False)
pre = P.selected("game")
try:
    pre = int(pre) if pre is not None else None
except ValueError:
    pre = None
c = st.columns([1, 1.6, 3])
seasons = D.seasons()
s0 = int(g.set_index("game_id").season.get(pre, seasons[0])) if pre else seasons[0]
season = c[0].selectbox("Season", seasons, index=P.index_of(seasons, s0), format_func=D.season_label, key="gc_season")
gs = g[g.season == season]
team = c[1].selectbox("Team", ["All teams"] + D.teams_in(season), format_func=lambda t: TEAM_NAME.get(t, t), key="gc_team")
if team != "All teams":
    gs = gs[(gs.home == team) | (gs.away == team)]
ids = gs.game_id.tolist()
if not ids:
    st.info("No games.")
    st.stop()
lab = {r.game_id: f"{r.date:%b %d} · {r.away} {int(r.ag)} @ {r.home} {int(r.hg)}{' OT' if r.ot else ''}"
       + (f" · {r['round']}" if r.playoffs else "") for _, r in gs.iterrows()}
gid = c[2].selectbox("Game", ids, index=P.index_of(ids, pre), format_func=lab.get, key=f"gc_game_{season}_{team}")
P.select("game", gid)
gm = gs.set_index("game_id").loc[gid]
home, away = gm.home, gm.away

tg = D.team_games()
def rec(t):
    x = tg[(tg.season == season) & (tg.team == t) & (tg.playoffs == gm.playoffs) & (tg.date <= gm.date)]
    return f"{int(x.win.sum())}-{int(len(x) - x.win.sum())} after this game"
sched = D.lake("schedule")
venue = ""
if len(sched) and pd.notna(gm.nll_id):
    v = sched[sched.nll_id == gm.nll_id]
    venue = v.venue.iat[0] if len(v) and isinstance(v.venue.iat[0], str) else ""
mid = (f"<div style='font-weight:700;color:var(--ink)'>FINAL{' / OT' if gm.ot else ''}</div>"
       f"<div>{gm.date:%a %b %d, %Y}</div><div>{venue}</div>"
       f"<div>{'Playoffs · ' + str(gm['round']) if gm.playoffs else 'Regular season'}</div>")
P.scoreboard(away, gm.ag, home, gm.hg, mid, rec(away), rec(home))

pg = D.player_games()
gg = D.goalie_games()
box = pg[pg.game_id == gid].copy()
gbox = gg[gg.game_id == gid].copy()
nm = D.names()
gl = D.lake("goals")
gl = gl[gl.game_id == gid].sort_values("sec")
pn = D.lake("penalties")
pn = pn[pn.game_id == gid].sort_values(["q", "time"], ascending=[True, False])

l, r = ui.flow([1, 1.25], 420, gap="large", key="gc_top")
with l:
    P.section("Scoring by quarter")
    if len(gl):
        q = gl.groupby(["q", "team"]).size().unstack(fill_value=0).reindex(columns=[away, home], fill_value=0)
        q.index = [{1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}.get(i, "OT") for i in q.index]
        q = q.groupby(level=0, sort=False).sum().T
        q["Total"] = q.sum(axis=1)
        q.insert(0, " ", [D.LOGO.get(t) if hasattr(D, "LOGO") else None for t in q.index])
        q.insert(1, "Team", [TEAM_NAME.get(t, t) for t in q.index])
        st.dataframe(q, hide_index=True, width="stretch", column_config={" ": P.LOGO_CFG})
    P.section("Team stats")
    def tot(t):
        b = box[box.team == t]
        gb = gbox[gbox.team == t]
        o = gbox[gbox.team != t]
        return {"Shots on goal": int(b.sog.sum()), "Shooting %": f"{b.g.sum() / max(b.sog.sum(), 1):.1%}",
                "Saves": f"{int(gb.sv.sum())} ({gb.sv.sum() / max(gb.sf.sum(), 1):.3f})", "Loose balls": int(b.lb.sum()),
                "Turnovers": int(b.to.sum()), "Caused turnovers": int(b.cto.sum()), "Blocked shots": int(b.blk.sum()),
                "Faceoffs": f"{int(b.fow.sum())}/{int(b.foa.sum())}" if b.foa.sum() else "—",
                "Power-play goals": int(b.ppg.sum()), "Short-handed goals": int(b.shg.sum()),
                "Penalty minutes": int(b.pim.sum())}
    ta, th = tot(away), tot(home)
    st.dataframe(pd.DataFrame({"Stat": list(ta), away: [str(v) for v in ta.values()], home: [str(v) for v in th.values()]}),
                 hide_index=True, width="stretch", height=35 * 12 + 3)
with r:
    P.section("Scoring flow", "Goal difference through the game (above zero = home team ahead).")
    if len(gl):
        f = gl.assign(d=np.where(gl.team == home, 1, -1)).assign(diff=lambda x: x.d.cumsum(), minute=lambda x: x.sec / 60)
        f = pd.concat([pd.DataFrame({"minute": [0], "diff": [0], "team": [""], "scorer": [np.nan]}), f], ignore_index=True)
        f["who"] = f.scorer.map(nm).fillna("")
        end = max(60, f.minute.max())
        f = pd.concat([f, pd.DataFrame({"minute": [end], "diff": [f["diff"].iloc[-1]], "who": [""]})], ignore_index=True)
        line = alt.Chart(f).mark_line(interpolate="step-after", color="#2a78d6").encode(
            x=alt.X("minute:Q", title="Minute", scale=alt.Scale(domain=[0, end]), axis=alt.Axis(values=[0, 15, 30, 45, 60])),
            y=alt.Y("diff:Q", title=f"{home} lead"))
        pts = alt.Chart(f[f.who != ""]).mark_circle(size=55).encode(
            x="minute:Q", y="diff:Q", color=alt.Color("team:N", scale=alt.Scale(domain=[away, home], range=[D.color(away), D.color(home)]),
                                                      legend=alt.Legend(orient="top", title=None)),
            tooltip=["who", "team", alt.Tooltip("minute:Q", format=".1f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#999", strokeDash=[3, 3]).encode(y="y:Q")
        st.altair_chart((zero + line + pts).properties(height=300), width="stretch")
        runs = []
        cur, n = None, 0
        for t in gl.team:
            n = n + 1 if t == cur else 1
            cur = t
            runs.append((t, n))
        best = max(runs, key=lambda x: x[1])
        st.caption(f"Longest run: {best[1]} straight goals by {TEAM_NAME.get(best[0], best[0])}. "
                   f"Lead changes: {int(((f['diff'].shift() * f['diff']) < 0).sum())}.")
    else:
        st.info("No timed goal data for this game.")

P.section("Box score")
cols = ui.flow(2, 520, gap="large", key="gc_box")
for col, t in zip(cols, (away, home)):
    with col:
        st.markdown(f"<div style='display:flex;align-items:center;gap:8px;font-weight:700;font-size:1.05rem;margin-bottom:6px'>"
                    f"{logo(t, 26)}{TEAM_NAME.get(t, t)}</div>", unsafe_allow_html=True)
        b = box[box.team == t].copy()
        b["Player"] = b.player.map(nm)
        b["_o"] = b.pos.map(D.POS_ORDER)
        b = b.sort_values(["pts", "g", "lb"], ascending=False)
        out = b[["num", "Player", "pos", "g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim"]].rename(columns={
            "num": "#", "pos": "Pos", "g": "G", "a": "A", "pts": "PTS", "sog": "SOG", "lb": "LB", "to": "TO", "cto": "CTO",
            "blk": "BLK", "pim": "PIM"})
        out["#"] = out["#"].fillna(0).astype(int).astype(str).replace("0", "")
        ev = st.dataframe(out, hide_index=True, width="stretch", height=35 * (len(out) + 1) + 3, on_select="rerun",
                          selection_mode="single-row", key=f"gc_box_{gid}_{t}")
        if ev and ev.selection and ev.selection.rows:
            pid = int(b.player.iloc[ev.selection.rows[0]])
            P.link_to("players", f"Profile: {nm.get(pid, pid)}", player=pid)
        P.download(out, f"box_{gid}_{t}", key=f"gc_csv_{gid}_{t}")
        gb = gbox[gbox.team == t].copy()
        gb["Goalie"] = gb.player.map(nm)
        gb["MIN"] = (gb.sec.fillna(0) / 60).round(0).astype(int)
        gb["SV%"] = gb.sv / gb.sf.replace(0, np.nan)
        gb["Dec"] = np.where(gb.win == 1, "W", np.where(gb.loss == 1, "L", ""))
        st.dataframe(gb[["Goalie", "Dec", "MIN", "sf", "sv", "ga", "SV%"]].rename(columns={"sf": "Shots", "sv": "Saves", "ga": "GA"}),
                     hide_index=True, width="stretch", column_config={"SV%": st.column_config.NumberColumn(format="%.3f")})

l2, r2 = ui.flow(2, 420, gap="large", key="gc_sum")
with l2:
    P.section("Scoring summary")
    if len(gl):
        s = gl.assign(Q=gl.q.map({1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}).fillna("OT"), Team=gl.team,
                      Scorer=gl.scorer.map(nm), Assists=[", ".join(nm.get(int(a), "") for a in (a1, a2) if pd.notna(a))
                                                          for a1, a2 in zip(gl.a1, gl.a2)],
                      Type=[" ".join(x for x, f in (("PP", pp), ("SH", sh), ("EN", en), ("GWG", gw)) if f)
                            for pp, sh, en, gw in zip(gl.pp, gl.sh, gl.en, gl.gw)])
        s["Score"] = [f"{a}-{h}" for a, h in zip((s.team == away).cumsum(), (s.team == home).cumsum())]
        s.insert(0, " ", s.Team.map(D.LOGO if hasattr(D, "LOGO") else {}))
        s["Assists"] = s.Assists.replace("", "Unassisted").fillna("Unassisted")
        st.dataframe(s[[" ", "Q", "time", "Team", "Scorer", "Assists", "Type", "Score"]].rename(columns={"time": "Time"}),
                     hide_index=True, width="stretch", height=min(560, 35 * (len(s) + 1) + 3), column_config={" ": P.LOGO_CFG})
        P.download(s[["Q", "time", "Team", "Scorer", "Assists", "Type", "Score"]], f"scoring_{gid}", key=f"gc_csv_sc_{gid}")
with r2:
    P.section("Penalties")
    if len(pn):
        x = pn.assign(Q=pn.q.map({1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}).fillna("OT"), Player=pn.player.map(nm).fillna("Bench"))
        x.insert(0, " ", x.team.map(D.LOGO if hasattr(D, "LOGO") else {}))
        st.dataframe(x[[" ", "Q", "time", "team", "Player", "type", "minutes", "severity"]].rename(columns={
            "time": "Time", "team": "Team", "type": "Infraction", "minutes": "Min", "severity": "Kind"}),
            hide_index=True, width="stretch", height=min(560, 35 * (len(x) + 1) + 3), column_config={" ": P.LOGO_CFG})
    else:
        st.info("No penalties recorded.")
