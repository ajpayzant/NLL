"""Leaderboards: every count and rate stat for runners and goalies, by season (or career), position and games."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Leaderboards", "Every stat, by season or career, position and games played.", kicker="League")

tab_r, tab_g, tab_t = st.tabs(["Runners", "Goalies", "Teams"])
with tab_r:
    c = st.columns([1.1, 1.2, 2.2, 1, 1.3])
    opts = ["Career"] + D.seasons()
    sv = c[0].selectbox("Season", opts, index=1, format_func=lambda s: s if s == "Career" else D.season_label(s), key="lb_season")
    po = P.scope_picker(key="lb_scope", container=c[1])
    pos = c[2].pills("Position", ["F", "T", "D"], selection_mode="multi", default=["F", "T", "D"], format_func=D.POS_NAME.get,
                     key="lb_pos") or ["F", "T", "D"]
    ps = D.player_seasons(po)
    if sv == "Career":
        sums = ["gp", "g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim", "ppg", "shg", "fow", "foa"]
        x = ps.groupby("player").agg(**{k: (k, "sum") for k in sums}, pos=("pos", lambda s: s.mode().iat[0]),
                                     team=("team", "last"), seasons=("season", "nunique"),
                                     first=("season", "min"), last=("season", "max")).reset_index()
        for k in ["g", "a", "pts", "sog", "lb", "to", "cto", "pim"]:
            x[f"{k}_g"] = x[k] / x.gp
        x["sh_pct"] = x.g / x.sog.where(x.sog > 0)
        x["fo_pct"] = x.fow / x.foa.where(x.foa > 0)
        x["name"] = x.player.map(D.names())
        dflt = 50
    else:
        x = ps[ps.season == sv].copy()
        dflt = max(1, int(x.gp.max() * 0.5)) if len(x) else 1
    min_gp = c[3].number_input("Min games", 1, 400, min(dflt, 400), key=f"lb_min_{sv}_{po}")
    STATS = {"Points": "pts", "Goals": "g", "Assists": "a", "Shots on goal": "sog", "Loose balls": "lb",
             "Caused turnovers": "cto", "Turnovers": "to", "Blocked shots": "blk", "Penalty minutes": "pim",
             "Power-play goals": "ppg", "Short-handed goals": "shg", "Points / game": "pts_g", "Goals / game": "g_g",
             "Assists / game": "a_g", "Loose balls / game": "lb_g", "Caused TOs / game": "cto_g", "Shooting %": "sh_pct",
             "Faceoff % (100+ taken)": "fo_pct"}
    stat = c[4].selectbox("Sort by", list(STATS), key="lb_stat")
    col = STATS[stat]
    x = x[(x.gp >= min_gp) & x.pos.isin(pos)]
    if col == "sh_pct":
        x = x[x.sog >= (30 if sv != "Career" else 200)]
    if col == "fo_pct":
        x = x[x.foa >= 100]
    x = x.sort_values(col, ascending=False).reset_index(drop=True)
    x.insert(0, "Rank", range(1, len(x) + 1))
    top = x.head(3)
    if len(top):
        cs = st.columns(3)
        for cc, r in zip(cs, top.itertuples()):
            v = getattr(r, col)
            with cc:
                P.stat_card(f"#{r.Rank} {stat}", r.name, sub=f"{r.team} · {D.POS_NAME[r.pos]} · "
                            + (f"{v:.1%}" if col in ("sh_pct", "fo_pct") else (f"{v:.2f}" if col.endswith("_g") else f"{int(v)}")),
                            team=str(r.team).split("/")[-1])
    out = x[["Rank", "name", "team", "pos", "gp", "g", "a", "pts", "pts_g", "sog", "sh_pct", "lb", "lb_g", "cto", "to", "blk",
             "pim", "ppg", "shg", "fo_pct"]].rename(columns={
        "name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "g": "G", "a": "A", "pts": "PTS", "pts_g": "PTS/G",
        "sog": "SOG", "sh_pct": "SH%", "lb": "LB", "lb_g": "LB/G", "cto": "CTO", "to": "TO", "blk": "BLK", "pim": "PIM",
        "ppg": "PPG", "shg": "SHG", "fo_pct": "FO%"})
    out["_t"] = x.team
    ev = P.table(out.head(300), {"SH%": P.PCT, "FO%": P.PCT, "PTS/G": st.column_config.NumberColumn(format="%.2f"),
                                 "LB/G": st.column_config.NumberColumn(format="%.2f"), "_t": None}, height=560,
                 logo_team="_t", on_select="rerun", selection_mode="single-row", key=f"lb_tbl_{sv}_{col}_{po}")
    if ev and ev.selection and ev.selection.rows:
        pid = int(x.player.iloc[ev.selection.rows[0]])
        P.link_to("players", f"Profile: {D.name_of(pid)}", player=pid)
    st.caption(f"{len(x)} players. Select a row for the player's profile. Blocked shots are recorded from 2021-22 on; "
               "faceoffs only for the players who take them.")

with tab_g:
    c = st.columns([1.1, 1.2, 1, 1.3])
    sv = c[0].selectbox("Season", D.seasons(), format_func=D.season_label, key="lbg_season")
    po = P.scope_picker(key="lbg_scope", container=c[1])
    gs = D.goalie_seasons(po)
    gs = gs[gs.season == sv]
    auto = int(min(150 if not po else 50, 0.4 * gs.sf.max())) if len(gs) else 150
    min_sf = c[2].number_input("Min shots faced", 0, 3000, auto, key=f"lbg_min_{sv}_{po}")
    GST = {"Save %": "sv_pct", "Goals saved above average": "gsaa", "Saves": "sv", "Wins": "w", "Goals-against average": "gaa",
           "Minutes": "min"}
    st_ = c[3].selectbox("Sort by", list(GST), key="lbg_stat")
    gc = GST[st_]
    gs = gs[gs.sf >= min_sf].sort_values(gc, ascending=gc == "gaa").reset_index(drop=True)
    out = gs[["name", "team", "gp", "starts", "w", "l", "min", "sf", "sv", "ga", "sv_pct", "gaa", "gsaa", "a", "lb"]].rename(columns={
        "name": "Goalie", "team": "Team", "gp": "GP", "starts": "Starts", "w": "W", "l": "L", "min": "MIN", "sf": "Shots",
        "sv": "Saves", "ga": "GA", "sv_pct": "SV%", "gaa": "GAA", "gsaa": "GSAA", "a": "A", "lb": "LB"})
    out["MIN"] = out.MIN.round(0)
    out["_t"] = gs.team
    P.table(out, {"SV%": st.column_config.NumberColumn(format="%.3f"), "GAA": st.column_config.NumberColumn(format="%.2f"),
                  "GSAA": st.column_config.NumberColumn(format="%+.1f", help="Goals saved above a league-average save % on the same shots"),
                  "_t": None}, logo_team="_t")
    st.caption("GSAA = shots faced × (1 − league save %) − goals allowed. GAA is per 60 minutes. Starts = 30+ minutes played.")

with tab_t:
    c = st.columns([1.1, 1.2, 3])
    sv = c[0].selectbox("Season", D.seasons(), format_func=D.season_label, key="lbt_season")
    po = P.scope_picker(key="lbt_scope", container=c[1])
    t = D.team_seasons(po)
    t = t[t.season == sv].sort_values("diff_g", ascending=False)
    out = pd.DataFrame({"Team": t.name, "W-L": t.w.astype(int).astype(str) + "-" + t.l.astype(int).astype(str), "GF/G": t.gf_g,
                        "GA/G": t.ga_g, "Diff/G": t.diff_g, "SOG/G": t.sog_g, "SH%": t.sh_pct, "SV%": t.sv_pct, "LB/G": t.lb_g,
                        "CTO/G": t.cto_g, "TO/G": t.to_g, "PIM/G": t.pim_g, "PPG/G": t.pp_g, "FO%": t.fo_pct, "_t": t.team})
    num = {k: st.column_config.NumberColumn(format="%.2f") for k in ["GF/G", "GA/G", "Diff/G", "SOG/G", "LB/G", "CTO/G", "TO/G", "PIM/G", "PPG/G"]}
    P.table(out, {**num, "SH%": P.PCT, "FO%": P.PCT, "SV%": st.column_config.NumberColumn(format="%.3f"), "_t": None}, logo_team="_t")
