"""Goalies & specialists: goaltending (save %, goals saved above average, workload, splits) and the faceoff men,
the roles headline production stats hide."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO

P.init_page("Goalies & specialists", "Goaltending and faceoffs: the specialist roles points don't show.", kicker="Players")
c = st.columns([1, 1.4, 3])
season = P.season_picker(container=c[0], key="sp_season")
po = P.scope_picker(key="sp_scope", container=c[1])
tg, tf, tb = st.tabs(["Goalies", "Faceoffs", "Defensive specialists"])
with tg:
    gs = D.goalie_seasons(po)
    gs = gs[gs.season == season]
    # default: about three full games' worth of shots per team game played so far, capped at 150
    auto = int(min(150 if not po else 40, max(20, 3 * gs.groupby("team").sf.sum().median() / max(gs.gp.max(), 1)))) if len(gs) else 150
    auto = int(round(min(auto, 0.4 * gs.sf.max()) / 5) * 5) if len(gs) else 150
    min_sf = st.slider("Min shots faced", 0, 1500, auto, 5, key=f"sp_min_{season}_{po}")
    q = gs[gs.sf >= min_sf].sort_values("gsaa", ascending=False)
    if q.empty:
        st.info("No goalies with that workload.")
    else:
        lg_sv = gs.sv.sum() / max(gs.sf.sum(), 1)
        k = st.columns(4)
        best = q.iloc[0]
        with k[0]:
            P.stat_card("Most goals saved above average", best["name"], sub=f"{best.gsaa:+.1f} GSAA · {best.sv_pct:.3f}", team=best.team.split("/")[-1])
        b2 = q.sort_values("sv_pct", ascending=False).iloc[0]
        with k[1]:
            P.stat_card("Best save %", b2["name"], sub=f"{b2.sv_pct:.3f} on {int(b2.sf)} shots", team=b2.team.split("/")[-1])
        b3 = q.sort_values("min", ascending=False).iloc[0]
        with k[2]:
            P.stat_card("Heaviest workload", b3["name"], sub=f"{b3['min']:.0f} minutes · {int(b3.sf)} shots", team=b3.team.split("/")[-1])
        with k[3]:
            P.stat_card("League save %", f"{lg_sv:.3f}", sub=f"{gs.ga.sum() / max(gs['min'].sum(), 1) * 60:.2f} goals against per 60")
        out = q[["name", "team", "gp", "starts", "w", "l", "min", "sf", "sv", "ga", "sv_pct", "gaa", "gsaa", "gsaa_60"]].rename(columns={
            "name": "Goalie", "team": "Team", "gp": "GP", "starts": "Starts", "w": "W", "l": "L", "min": "MIN", "sf": "Shots",
            "sv": "Saves", "ga": "GA", "sv_pct": "SV%", "gaa": "GAA", "gsaa": "GSAA", "gsaa_60": "GSAA/60"})
        out["MIN"] = out.MIN.round(0)
        out["_t"] = q.team
        P.table(out, {"SV%": st.column_config.NumberColumn(format="%.3f"), "GAA": st.column_config.NumberColumn(format="%.2f"),
                      "GSAA": st.column_config.NumberColumn(format="%+.1f"), "GSAA/60": st.column_config.NumberColumn(format="%+.2f"),
                      "_t": None}, logo_team="_t")
        d = q.assign(logo=q.team.str.split("/").str[-1].map(LOGO))
        base = alt.Chart(d).encode(x=alt.X("sf:Q", title="Shots faced"), y=alt.Y("sv_pct:Q", title="Save %", scale=alt.Scale(zero=False),
                                                                                  axis=alt.Axis(format=".3f")),
                                   tooltip=["name", "team", "sf", alt.Tooltip("sv_pct:Q", format=".3f"), alt.Tooltip("gsaa:Q", format="+.1f")])
        rule = alt.Chart(pd.DataFrame({"y": [lg_sv]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q")
        st.altair_chart((rule + base.mark_image(width=22, height=22).encode(url="logo:N")
                         + base.mark_text(dy=-15, fontSize=10).encode(text="name:N")).properties(height=380), width="stretch")
        st.caption("Dashed line: league save %. Save % barely repeats season to season (r about 0.2), so a big gap on a small "
                   "workload is mostly luck. GSAA = shots × (1 − league save %) − goals allowed.")
        P.section("Goalie game log")
        gid = st.selectbox("Goalie", list(q.player), format_func=D.name_of, key=f"sp_g_{season}")
        gl = D.goalie_games()
        x = gl[(gl.player == gid) & (gl.season == season) & (gl.playoffs == po)].sort_values("date")
        x = x.assign(svp=x.sv / x.sf.replace(0, np.nan), n=range(1, len(x) + 1))
        st.altair_chart((alt.Chart(x).mark_bar(color="#2a78d6", opacity=.8).encode(
            x=alt.X("n:O", title="Game"), y=alt.Y("svp:Q", title="Save %", scale=alt.Scale(domain=[.5, 1]), axis=alt.Axis(format=".2f")),
            tooltip=[alt.Tooltip("date:T"), "sf", "ga", alt.Tooltip("svp:Q", format=".3f")])
            + alt.Chart(pd.DataFrame({"y": [lg_sv]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q")).properties(height=220),
            width="stretch")
        P.link_to("players", f"Profile: {D.name_of(gid)}", player=int(gid))
with tf:
    ps = D.player_seasons(po)
    ps = ps[(ps.season == season) & (ps.foa >= 30)].copy()
    if ps.empty:
        st.info("No faceoff data for that season (faceoffs are recorded only for the players who take them).")
    else:
        ps["fo_g"] = ps.foa / ps.gp
        ps["net_g"] = (2 * ps.fow - ps.foa) / ps.gp
        ps = ps.sort_values("foa", ascending=False)
        lg_t = D.team_seasons(po)
        out = ps[["name", "team", "pos", "gp", "fow", "foa", "fo_pct", "fo_g", "net_g", "lb_g", "pts"]].rename(columns={
            "name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "fow": "Won", "foa": "Taken", "fo_pct": "FO%", "fo_g": "Taken/G",
            "net_g": "Net wins/G", "lb_g": "LB/G", "pts": "PTS"})
        out["_t"] = ps.team
        P.table(out, {"FO%": P.PCT, "Taken/G": st.column_config.NumberColumn(format="%.1f"),
                      "Net wins/G": st.column_config.NumberColumn(format="%+.1f"), "LB/G": st.column_config.NumberColumn(format="%.1f"),
                      "_t": None}, logo_team="_t")
        d = ps[ps.foa >= 100]
        if len(d):
            st.altair_chart(alt.Chart(d).mark_circle(size=90, color="#2a78d6").encode(
                x=alt.X("foa:Q", title="Faceoffs taken"), y=alt.Y("fo_pct:Q", title="Faceoff %", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                tooltip=["name", "team", "foa", alt.Tooltip("fo_pct:Q", format=".1%")]).properties(height=320), width="stretch")
        st.caption("Players with 30+ faceoffs. In box lacrosse a faceoff win is worth little over a game (the other team "
                   "soon has the ball back on a 30-second clock), so GAR credits only a sliver of each net win.")
with tb:
    ps = D.player_seasons(po)
    ps = ps[(ps.season == season) & ps.pos.isin(["D", "T"])]
    mg = max(3, int(ps.gp.max() * .4)) if len(ps) else 3
    ps = ps[ps.gp >= mg].copy()
    ps["blk_g"] = ps.blk / ps.gp
    board, _, _ = D.ratings()
    b = board[(board.season == season)].set_index("player")
    ps["def_g"] = ps.player.map(b.c_def)
    ps["gar_g"] = ps.player.map(b.gar_g)
    ps = ps.sort_values("cto_g", ascending=False)
    out = ps[["name", "team", "pos", "gp", "lb_g", "cto_g", "blk_g", "to_g", "pim_g", "pts_g", "def_g", "gar_g"]].rename(columns={
        "name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "lb_g": "LB/G", "cto_g": "CTO/G", "blk_g": "BLK/G", "to_g": "TO/G",
        "pim_g": "PIM/G", "pts_g": "PTS/G", "def_g": "Team defence/G", "gar_g": "GAR/g"})
    out["_t"] = ps.team
    P.table(out, {**{c_: st.column_config.NumberColumn(format="%.2f") for c_ in ["LB/G", "CTO/G", "BLK/G", "TO/G", "PIM/G", "PTS/G"]},
                  "Team defence/G": st.column_config.NumberColumn(format="%+.2f", help="Share of the goalie's saves above average credited to the dressed defence"),
                  "GAR/g": st.column_config.NumberColumn(format="%+.2f"), "_t": None}, height=520, logo_team="_t")
    st.caption(f"Defence and transition players with {mg}+ games, by caused turnovers per game. Box scores don't see "
               "on-ball defence; this is what they do record. Blocked shots from 2021-22 on.")
