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

P.init_page("Goalies & specialists", "Goaltending, faceoffs and defence: the specialist roles points don't show.",
            kicker="Players")
season = P.season_picker(key="sp_season")
po = P.scope_picker(key="sp_scope")
NUM2 = st.column_config.NumberColumn(format="%.2f")
SV3 = st.column_config.NumberColumn(format="%.3f")


def rank_of(pool: pd.DataFrame, col: str, v, low=False) -> str:
    x = pool[col].dropna()
    if pd.isna(v) or x.empty:
        return ""
    return f"#{int(((x < v) if low else (x > v)).sum()) + 1} of {len(x)}"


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
        k = P.ui.flow(4, 240, key="sp_g_cards")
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
        P.table(out, {"SV%": SV3, "GAA": NUM2, "GSAA": st.column_config.NumberColumn(format="%+.1f"),
                      "GSAA/60": st.column_config.NumberColumn(format="%+.2f"), "_t": None}, logo_team="_t",
                csv=f"goalies_{season}{'_playoffs' if po else ''}")
        d = q.assign(logo=q.team.str.split("/").str[-1].map(LOGO))
        base = alt.Chart(d).encode(x=alt.X("sf:Q", title="Shots faced"), y=alt.Y("sv_pct:Q", title="Save %", scale=alt.Scale(zero=False),
                                                                                  axis=alt.Axis(format=".3f")),
                                   tooltip=["name", "team", "sf", alt.Tooltip("sv_pct:Q", format=".3f"), alt.Tooltip("gsaa:Q", format="+.1f")])
        rule = alt.Chart(pd.DataFrame({"y": [lg_sv]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q")
        st.altair_chart((rule + base.mark_image(width=22, height=22).encode(url="logo:N")
                         + base.mark_text(dy=-15, fontSize=10).encode(text="name:N")).properties(height=380), width="stretch")
        st.caption("Dashed line: league save %. Save % barely repeats season to season (r about 0.2), so a big gap on a small "
                   "workload is mostly luck. GSAA = shots × (1 − league save %) − goals allowed.")

        # ---- save quality: game-to-game consistency and where the goals came from (no shot locations in NLL data)
        P.section("Save quality", "Box scores carry no shot locations, so quality here is consistency: how often a goalie "
                  "gave his team a start at or above league save %, how often it fell apart, and the share of goals "
                  "he allowed on opposing power plays.")
        gl = D.goalie_games()
        gsel = gl[(gl.season == season) & (gl.playoffs == po) & gl.player.isin(q.player) & (gl.sec >= 1800) & (gl.sf > 0)].copy()
        if gsel.empty:
            st.info("No starts.")
        else:
            gsel["svp"] = gsel.sv / gsel.sf
            goals = D.lake("goals")
            gz = goals[goals.game_id.isin(gsel.game_id)]
            ppa = gz[gz.pp & ~gz.en].groupby(["game_id", "team"]).size()          # power-play goals, by scoring team
            alla = gz[~gz.en].groupby(["game_id", "team"]).size()
            tgm = D.team_games().set_index(["game_id", "team"]).opp
            gsel["opp"] = [tgm.get((a, b)) for a, b in zip(gsel.game_id, gsel.team)]
            solo = gl[gl.game_id.isin(gsel.game_id)].groupby(["game_id", "team"]).player.nunique()
            gsel["solo"] = [solo.get((a, b), 0) == 1 for a, b in zip(gsel.game_id, gsel.team)]
            gsel["pp_ga"] = [ppa.get((a, o), 0) for a, o in zip(gsel.game_id, gsel.opp)]
            gsel["log_ga"] = [alla.get((a, o), 0) for a, o in zip(gsel.game_id, gsel.opp)]
            sq = gsel.groupby("player").agg(starts=("game_id", "size"), good=("svp", lambda x: (x >= lg_sv).mean()),
                                            bad=("svp", lambda x: (x < .700).mean()), med=("svp", "median"),
                                            sd=("svp", "std")).reset_index()
            so = gsel[gsel.solo & (gsel.log_ga > 0)].groupby("player").agg(pp=("pp_ga", "sum"), lga=("log_ga", "sum"))
            sq["pp_share"] = sq.player.map(so.pp / so.lga)
            sq["name"] = sq.player.map(D.names())
            sq["team"] = sq.player.map(q.set_index("player").team)
            sq = sq.sort_values("good", ascending=False)
            sqo = pd.DataFrame({"Goalie": sq.name, "Starts": sq.starts, "Starts at/above league SV%": sq.good,
                                "Starts below .700": sq.bad, "Median start SV%": sq.med, "Start-to-start spread": sq.sd,
                                "GA on opp. power play": sq.pp_share, "_t": sq.team})
            P.table(sqo, {"Starts at/above league SV%": P.PCT, "Starts below .700": P.PCT, "Median start SV%": SV3,
                          "Start-to-start spread": st.column_config.NumberColumn(format="%.3f", help="Standard deviation of save % across starts"),
                          "GA on opp. power play": st.column_config.NumberColumn(format="percent", help="Share of goals allowed (empty-net goals excluded) "
                                                                                  "that came on the opponent's power play; games he played alone"),
                          "_t": None}, logo_team="_t", csv=f"save_quality_{season}")
            dist = gsel.assign(Goalie=gsel.player.map(D.names()))
            order = list(sq.name)
            st.altair_chart((alt.Chart(dist).mark_boxplot(extent=1.5, color="#2a78d6", size=14).encode(
                y=alt.Y("Goalie:N", sort=order, title=None), x=alt.X("svp:Q", title="Save % by start", scale=alt.Scale(domain=[.5, 1]),
                                                                     axis=alt.Axis(format=".2f")))
                + alt.Chart(pd.DataFrame({"v": [lg_sv]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="v:Q"))
                .properties(height=24 * len(order) + 40), width="stretch")
            st.caption("Starts = 30+ minutes. Box: middle half of his starts; line: median; dashed: league save %.")

        # ---- goalie explorer
        P.section("Goalie explorer", "One goalie's season: league ranks, game log and save % by game.")
        gopts = list(q.player)
        pre = P.selected("player")
        try:
            pre = int(pre) if pre is not None else None
        except ValueError:
            pre = None
        gid = st.selectbox("Goalie", gopts, index=P.index_of(gopts, pre), format_func=D.name_of, key=f"sp_g_{season}_{po}")
        P._register(f"sp_g_{season}_{po}")
        gr = q.set_index("player").loc[gid]
        kk = P.ui.flow(5, 140, key="sp_gx_cards")
        for cc, (a_, b_, s_) in zip(kk, [("Record", f"{int(gr.w)}-{int(gr.l)}", f"{int(gr.gp)} games · {int(gr.starts)} starts"),
                                         ("Save %", f"{gr.sv_pct:.3f}", rank_of(q, "sv_pct", gr.sv_pct)),
                                         ("GSAA", f"{gr.gsaa:+.1f}", rank_of(q, "gsaa", gr.gsaa)),
                                         ("GAA", f"{gr.gaa:.2f}", rank_of(q, "gaa", gr.gaa, low=True)),
                                         ("Shots faced / 60", f"{gr.sf / max(gr['min'], 1) * 60:.1f}", f"{int(gr.sf)} shots")]):
            with cc:
                P.stat_card(a_, b_, sub=s_ or None)
        x = gl[(gl.player == gid) & (gl.season == season) & (gl.playoffs == po)].sort_values("date")
        x = x.assign(svp=x.sv / x.sf.replace(0, np.nan), n=range(1, len(x) + 1))
        st.altair_chart((alt.Chart(x).mark_bar(color="#2a78d6", opacity=.8).encode(
            x=alt.X("n:O", title="Game"), y=alt.Y("svp:Q", title="Save %", scale=alt.Scale(domain=[.5, 1]), axis=alt.Axis(format=".2f")),
            tooltip=[alt.Tooltip("date:T"), "sf", "ga", alt.Tooltip("svp:Q", format=".3f")])
            + alt.Chart(pd.DataFrame({"y": [lg_sv]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q")).properties(height=220),
            width="stretch")
        tgm2 = D.team_games().set_index(["game_id", "team"])
        glog = pd.DataFrame({"Date": x.date.dt.strftime("%a %b %d").to_numpy(),
                             "Opp": [tgm2.opp.get((a, b), "") for a, b in zip(x.game_id, x.team)],
                             "MIN": (x.sec / 60).round(0).to_numpy(), "Shots": x.sf.to_numpy(), "Saves": x.sv.to_numpy(),
                             "GA": x.ga.to_numpy(), "SV%": x.svp.to_numpy(),
                             "Dec": np.where(x.win == 1, "W", np.where(x.loss == 1, "L", ""))}).iloc[::-1]
        st.dataframe(glog, hide_index=True, width="stretch", height=min(420, 35 * (len(glog) + 1) + 3), column_config={"SV%": SV3})
        P.download(glog, f"goalie_log_{D.name_of(gid)}_{season}", key="sp_csv_glog")
        P.link_to("players", f"Profile: {D.name_of(gid)}", player=int(gid))

with tf:
    ps = D.player_seasons(po)
    ps = ps[(ps.season == season) & (ps.foa > 0)].copy()
    if ps.empty:
        st.info("No faceoff data for that season (faceoffs are recorded only for the players who take them).")
    else:
        # share of his team's faceoffs taken in the games he played: the faceoff specialist takes most of them
        pgf = D.player_games()
        pgf = pgf[(pgf.season == season) & (pgf.playoffs == po)]
        tot = pgf.groupby(["game_id", "team"]).foa.transform("sum")
        share = (pgf.foa.groupby(pgf.player).sum() / tot.groupby(pgf.player).sum())
        ps["share"] = ps.player.map(share)
        ps["fo_g"] = ps.foa / ps.gp
        ps["net_g"] = (2 * ps.fow - ps.foa) / ps.gp
        ps["spec"] = ps.share >= 0.3
        c = st.columns([1.2, 2.4])
        min_fo = c[0].number_input("Min faceoffs", 1, 2000, 30 if not po else 10, step=5, key=f"sp_fo_min_{po}")
        incl = c[1].toggle("Include non-specialists", value=False, key="sp_fo_all",
                           help="Off: only players who take 30%+ of their team's faceoffs in their games. On: anyone who took "
                                "the minimum, e.g. a transition player who steps in when the specialist is out.")
        fx = ps[(ps.foa >= min_fo) & (ps.spec | incl)].sort_values("fo_pct", ascending=False)
        if fx.empty:
            st.info("No players with that many faceoffs.")
        else:
            lg_fo = ps.fow.sum() / max(ps.foa.sum(), 1)
            out = fx[["name", "team", "pos", "gp", "fow", "foa", "fo_pct", "fo_g", "share", "net_g", "lb_g", "pts"]].rename(columns={
                "name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "fow": "Won", "foa": "Taken", "fo_pct": "FO%",
                "fo_g": "Taken/G", "share": "Team share", "net_g": "Net wins/G", "lb_g": "LB/G", "pts": "PTS"})
            out["_t"] = fx.team
            P.table(out, {"FO%": P.PCT, "Team share": P.PCT, "Taken/G": st.column_config.NumberColumn(format="%.1f"),
                          "Net wins/G": st.column_config.NumberColumn(format="%+.1f"), "LB/G": st.column_config.NumberColumn(format="%.1f"),
                          "_t": None}, logo_team="_t", csv=f"faceoffs_{season}")
            st.caption(f"{len(fx)} players with {min_fo}+ faceoffs{'' if incl else ' who take 30%+ of their team’s draws'}. "
                       "Team share = his faceoffs over his team's in the games he played. In box lacrosse a faceoff win is "
                       "worth little over a game (the other team soon has the ball back on a 30-second clock), so GAR "
                       "credits only a sliver of each net win.")
            P.section("Win rate vs volume", "Each dot is a player; the dashed line is 50%. Specialists take the volume; "
                      "a high win rate on a handful of draws is mostly noise.")
            vd = fx.assign(Role=np.where(fx.spec, "Specialist", "Other"))
            st.altair_chart((alt.Chart(vd).mark_circle(size=90, opacity=.85).encode(
                x=alt.X("foa:Q", title="Faceoffs taken"),
                y=alt.Y("fo_pct:Q", title="Faceoff %", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                color=alt.Color("Role:N", scale=alt.Scale(domain=["Specialist", "Other"], range=["#2a78d6", "#b9b8b1"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["name", "team", "foa", alt.Tooltip("fo_pct:Q", format=".1%"), alt.Tooltip("share:Q", format=".0%")])
                + alt.Chart(pd.DataFrame({"y": [.5]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q"))
                .properties(height=320), width="stretch")
            st.caption(f"League faceoff % among these players: {lg_fo:.1%} (every draw has a winner, so the league total is 50%).")

            P.section("Faceoff explorer", "One player's draws: league ranks, game log and win rate by game.")
            fopts = list(fx.sort_values("foa", ascending=False).player)
            pre = P.selected("player")
            try:
                pre = int(pre) if pre is not None else None
            except ValueError:
                pre = None
            fid = st.selectbox("Player", fopts, index=P.index_of(fopts, pre), format_func=D.name_of, key=f"sp_fo_{season}_{po}")
            P._register(f"sp_fo_{season}_{po}")
            fr = fx.set_index("player").loc[fid]
            kk = P.ui.flow(5, 140, key="sp_fx_cards")
            for cc, (a_, b_, s_) in zip(kk, [("Faceoff %", f"{fr.fo_pct:.1%}", rank_of(fx, "fo_pct", fr.fo_pct)),
                                             ("Taken / game", f"{fr.fo_g:.1f}", rank_of(fx, "fo_g", fr.fo_g)),
                                             ("Net wins / game", f"{fr.net_g:+.1f}", rank_of(fx, "net_g", fr.net_g)),
                                             ("Team share", f"{fr.share:.0%}", "of his team's draws"),
                                             ("Loose balls / game", f"{fr.lb_g:.1f}", rank_of(fx, "lb_g", fr.lb_g))]):
                with cc:
                    P.stat_card(a_, b_, sub=s_ or None)
            fl = pgf[(pgf.player == fid) & (pgf.foa > 0)].sort_values("date")
            tgm3 = D.team_games().set_index(["game_id", "team"])
            fl = fl.assign(pct=fl.fow / fl.foa, n=range(1, len(fl) + 1),
                           opp=[tgm3.opp.get((a, b), "") for a, b in zip(fl.game_id, fl.team)])
            st.altair_chart((alt.Chart(fl).mark_bar(color="#2a78d6", opacity=.8).encode(
                x=alt.X("n:O", title="Game"), y=alt.Y("pct:Q", title="Faceoff %", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("date:T"), "opp", "fow", "foa", alt.Tooltip("pct:Q", format=".0%")])
                + alt.Chart(pd.DataFrame({"y": [.5]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q")).properties(height=220),
                width="stretch")
            flog = pd.DataFrame({"Date": fl.date.dt.strftime("%a %b %d").to_numpy(), "Opp": fl.opp.to_numpy(),
                                 "Won": fl.fow.to_numpy(), "Taken": fl.foa.to_numpy(), "FO%": fl.pct.to_numpy(),
                                 "LB": fl.lb.to_numpy(), "PTS": fl.pts.to_numpy()}).iloc[::-1]
            st.dataframe(flog, hide_index=True, width="stretch", height=min(420, 35 * (len(flog) + 1) + 3), column_config={"FO%": P.PCT})
            P.download(flog, f"faceoff_log_{D.name_of(fid)}_{season}", key="sp_csv_flog")
            P.link_to("players", f"Profile: {D.name_of(fid)}", player=int(fid))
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
                  "GAR/g": st.column_config.NumberColumn(format="%+.2f"), "_t": None}, height=520, logo_team="_t",
            csv=f"defensive_specialists_{season}")
    st.caption(f"Defence and transition players with {mg}+ games, by caused turnovers per game. Box scores don't see "
               "on-ball defence; this is what they do record. Blocked shots from 2021-22 on.")
