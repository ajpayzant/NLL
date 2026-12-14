"""Leaderboards: players, goalies, teams and team defence over a season, a career or the last 5 / 10 games."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Leaderboards", "Every stat for players, goalies, teams and team defence: season, career or recent form.",
            kicker="League")
season = P.season_picker(key="lb_season_sb")
po = P.scope_picker(key="lb_scope_sb")
c = st.columns([2.2, 2.2])
board = c[0].segmented_control("Leaderboard", ["Players", "Goalies", "Teams", "Defence"], default="Players",
                               key="lb_board") or "Players"
scope = P.window_picker("lb_window", container=c[1])
n = D.scope_n(scope)
span = D.scope_label(scope, season) + (" · playoffs" if po else "")
NUM2 = st.column_config.NumberColumn(format="%.2f")
SV3 = st.column_config.NumberColumn(format="%.3f")


def _default_min(gp: pd.Series, career_default: int) -> int:
    if scope == "Career":
        return career_default
    if not len(gp):
        return 1
    if n:
        return int(min(n, gp.max()))
    return max(1, int(gp.max() * 0.5))


def _cards(x: pd.DataFrame, col: str, stat: str, fmt, who: str, team_col: str = "team"):
    top = x.head(3)
    if not len(top):
        return
    cs = P.ui.flow(3, 240, key=f"lb_cards_{board}")
    for cc, (_, r) in zip(cs, top.iterrows()):
        with cc:
            P.stat_card(f"#{int(r.Rank)} {stat}", r[who], sub=fmt(r), team=str(r[team_col]).split("/")[-1])


def _rank(x: pd.DataFrame, col: str, low: bool) -> pd.DataFrame:
    x = x.sort_values(col, ascending=low, na_position="last").reset_index(drop=True)
    x.insert(0, "Rank", range(1, len(x) + 1))
    return x


if board == "Players":
    c = st.columns([2.2, 1, 1.6, 1.2])
    pos = c[0].pills("Position", ["F", "T", "D"], selection_mode="multi", default=["F", "T", "D"], format_func=D.POS_NAME.get,
                     key="lb_pos") or ["F", "T", "D"]
    x = D.player_scope(po, scope, season)
    if x.empty:
        st.info(f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}.")
        st.stop()
    min_gp = c[1].number_input("Min games", 1, 400, min(_default_min(x.gp, 50), 400), key=f"lb_min_{scope}_{season}_{po}")
    STATS = {"Points": "pts", "Goals": "g", "Assists": "a", "Shots on goal": "sog", "Loose balls": "lb",
             "Caused turnovers": "cto", "Turnovers": "to", "Blocked shots": "blk", "Penalty minutes": "pim",
             "Power-play goals": "ppg", "Short-handed goals": "shg", "Faceoffs won": "fow", "Points / game": "pts_g",
             "Goals / game": "g_g", "Assists / game": "a_g", "Shots on goal / game": "sog_g", "Loose balls / game": "lb_g",
             "Caused TOs / game": "cto_g", "Turnovers / game": "to_g", "Blocked shots / game": "blk_g",
             "Shooting %": "sh_pct", "Faceoff %": "fo_pct"}
    stat = c[2].selectbox("Sort by", list(STATS), key="lb_stat")
    allc = c[3].toggle("All columns", key="lb_all", help="Every stat, totals and per game")
    col = STATS[stat]
    x = x[(x.gp >= min_gp) & x.pos.isin(pos)]
    if col == "sh_pct":      # enough shots to mean something; early in a season, a quarter of the busiest shooter's
        x = x[x.sog >= min({None: 30, 5: 10, 10: 20}[n] * (7 if scope == "Career" else 1), max(1, 0.25 * x.sog.max()))]
    if col == "fo_pct":
        x = x[x.foa >= min({None: 100, 5: 30, 10: 60}[n], max(1, 0.25 * x.foa.max()))]
    x = _rank(x.dropna(subset=[col]) if col in ("sh_pct", "fo_pct", "blk", "blk_g") else x, col, col in ("to", "to_g", "pim"))
    _cards(x, col, stat, lambda r: f"{r.team} · {D.POS_NAME.get(r.pos, r.pos)} · "
           + (f"{r[col]:.1%}" if col in ("sh_pct", "fo_pct") else (f"{r[col]:.2f}" if col.endswith("_g") else f"{int(r[col])}")), "name")
    REN = {"name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "g": "G", "a": "A", "pts": "PTS", "pts_g": "PTS/G",
           "g_g": "G/G", "a_g": "A/G", "sog": "SOG", "sog_g": "SOG/G", "sh_pct": "SH%", "lb": "LB", "lb_g": "LB/G", "cto": "CTO",
           "cto_g": "CTO/G", "to": "TO", "to_g": "TO/G", "blk": "BLK", "blk_g": "BLK/G", "pim": "PIM", "pim_g": "PIM/G",
           "ppg": "PPG", "shg": "SHG", "fow": "FOW", "foa": "FO taken", "fo_pct": "FO%", "fo_g": "FO taken/G",
           "seasons": "Seasons"}
    cols = (["Rank", "name", "team", "pos", "gp", "g", "a", "pts", "pts_g", "sog", "sh_pct", "lb", "lb_g", "cto", "to", "blk",
             "pim", "ppg", "fo_pct"] if not allc else
            ["Rank", "name", "team", "pos", "gp", "g", "g_g", "a", "a_g", "pts", "pts_g", "sog", "sog_g", "sh_pct", "lb", "lb_g",
             "cto", "cto_g", "to", "to_g", "blk", "blk_g", "pim", "pim_g", "ppg", "shg", "fow", "foa", "fo_pct", "fo_g"])
    if scope == "Career" and "seasons" in x:
        cols.insert(4, "seasons")
    out = x[cols].rename(columns=REN)
    out["_t"] = x.team
    cfg = {k: NUM2 for k in ["PTS/G", "G/G", "A/G", "SOG/G", "LB/G", "CTO/G", "TO/G", "BLK/G", "PIM/G", "FO taken/G"]}
    ev = P.table(out.head(300), {**cfg, "SH%": P.PCT, "FO%": P.PCT, "_t": None}, height=560, logo_team="_t",
                 on_select="rerun", selection_mode="single-row", key=f"lb_tbl_{scope}_{season}_{col}_{po}_{allc}")
    if ev and ev.selection and ev.selection.rows:
        pid = int(x.player.iloc[ev.selection.rows[0]])
        P.link_to("players", f"Profile: {D.name_of(pid)}", player=pid)
    P.download(out, f"player_leaders_{scope}_{season if scope != 'Career' else 'career'}_{col}", key="lb_csv_p")
    st.caption(f"{span}. {len(x)} players. Select a row for the player's profile. Blocked shots are recorded from "
               "2021-22 on; faceoffs only for the players who take them. Last 5 / Last 10 = each player's last games of "
               "the season chosen.")

elif board == "Goalies":
    c = st.columns([1.2, 1.6, 1.2])
    gs = D.goalie_scope(po, scope, season)
    if gs.empty:
        st.info(f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}.")
        st.stop()
    if scope == "Career":
        auto = 1500
    else:      # season: 150 shots (40 in playoffs); last N: 20 per game; never above 40% of the busiest goalie
        auto = int(min(20 * n if n else (40 if po else 150), 0.4 * gs.sf.max()))
    min_sf = c[0].number_input("Min shots faced", 0, 30000, max(0, auto), key=f"lbg_min_{scope}_{season}_{po}")
    GST = {"Goals saved above average": ("gsaa", False), "Save %": ("sv_pct", False), "Saves": ("sv", False),
           "Wins": ("w", False), "Goals-against average": ("gaa", True), "GSAA / 60": ("gsaa_60", False),
           "Minutes": ("min", False)}
    st_ = c[1].selectbox("Sort by", list(GST), key="lbg_stat")
    allc = c[2].toggle("All columns", key="lbg_all")
    gc, low = GST[st_]
    gs = _rank(gs[gs.sf >= min_sf], gc, low)
    _cards(gs, gc, st_, lambda r: f"{r.team} · {r.sv_pct:.3f} · {r.gsaa:+.1f} GSAA", "name")
    cols = ["Rank", "name", "team", "gp", "w", "l", "sf", "sv", "ga", "sv_pct", "gaa", "gsaa"]
    if allc:
        cols = ["Rank", "name", "team", "gp", "starts", "w", "l", "min", "sf", "sf_60", "sv", "ga", "sv_pct", "lg_sv", "gaa",
                "gsaa", "gsaa_60", "a", "lb"]
    out = gs[cols].rename(columns={
        "name": "Goalie", "team": "Team", "gp": "GP", "starts": "Starts", "w": "W", "l": "L", "min": "MIN", "sf": "Shots",
        "sf_60": "Shots/60", "sv": "Saves", "ga": "GA", "sv_pct": "SV%", "lg_sv": "League SV%", "gaa": "GAA", "gsaa": "GSAA",
        "gsaa_60": "GSAA/60", "a": "A", "lb": "LB"})
    if "MIN" in out:
        out["MIN"] = out.MIN.round(0)
    out["_t"] = gs.team
    P.table(out, {"SV%": SV3, "League SV%": SV3, "GAA": NUM2, "Shots/60": st.column_config.NumberColumn(format="%.1f"),
                  "GSAA": st.column_config.NumberColumn(format="%+.1f", help="Goals saved above a league-average save % on the same shots"),
                  "GSAA/60": st.column_config.NumberColumn(format="%+.2f"), "_t": None}, logo_team="_t", height=560)
    P.download(out, f"goalie_leaders_{scope}_{season if scope != 'Career' else 'career'}", key="lb_csv_g")
    st.caption(f"{span}. GSAA = shots faced × (1 − league save % that season) − goals allowed. GAA is per 60 minutes. "
               "Starts = 30+ minutes played.")

else:
    t = D.team_scope(po, scope, season)
    if t.empty:
        st.info(f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}.")
        st.stop()
    if board == "Teams":
        TST = {"Goal difference / game": ("diff_g", False), "Win %": ("win_pct", False), "Goals for / game": ("gf_g", False),
               "Shots on goal / game": ("sog_g", False), "Shooting %": ("sh_pct", False), "Loose balls / game": ("lb_g", False),
               "Loose-ball share": ("lb_share", False), "Caused turnovers / game": ("cto_g", False),
               "Turnovers / game": ("to_g", True), "Power-play goals / game": ("pp_g", False), "Faceoff %": ("fo_pct", False),
               "Assists per goal": ("ast_rate", False), "Penalty minutes / game": ("pim_g", True)}
    else:
        st.caption("Team defence: what opponents managed against each team. Every column is ranked so the best defence "
                   "comes first (fewer goals, shots and power-play goals against is better).")
        TST = {"Goals against / game": ("ga_g", True), "Shots on goal against / game": ("sog_a_g", True),
               "Save %": ("sv_pct", False), "Opponent shooting %": ("opp_sh_pct", True),
               "Caused turnovers / game": ("cto_g", False), "Opponent turnovers / game": ("to_a_g", False),
               "Opponent loose balls / game": ("lb_a_g", True), "Blocked shots / game": ("blk_g", False),
               "Power-play goals against / game": ("ppg_a_g", True), "Penalty minutes / game": ("pim_g", True)}
    c = st.columns([1.8, 1.2])
    st_ = c[0].selectbox("Rank by", list(TST), key=f"lbt_stat_{board}")
    allc = c[1].toggle("All columns", key=f"lbt_all_{board}")
    tc, low = TST[st_]
    t = _rank(t.dropna(subset=[tc]), tc, low)
    if t.empty:
        st.info(f"{st_} isn't recorded for that span.")
        st.stop()
    pct = tc in ("win_pct", "sh_pct", "lb_share", "fo_pct", "opp_sh_pct")
    _cards(t, tc, st_, lambda r: f"{int(r.w)}-{int(r.l)} · " + (f"{r[tc]:.3f}" if tc == "sv_pct" else f"{r[tc]:.1%}" if pct else f"{r[tc]:.2f}"),
           "name")
    base = {"Rank": t.Rank, "Team": t.name, "GP": t.gp, "W-L": t.w.astype(int).astype(str) + "-" + t.l.astype(int).astype(str)}
    if board == "Teams":
        cols = {"GF/G": t.gf_g, "GA/G": t.ga_g, "Diff/G": t.diff_g, "SOG/G": t.sog_g, "SH%": t.sh_pct, "SV%": t.sv_pct,
                "LB/G": t.lb_g, "CTO/G": t.cto_g, "TO/G": t.to_g, "PIM/G": t.pim_g, "PPG/G": t.pp_g, "FO%": t.fo_pct}
        if allc:
            cols.update({"W%": t.win_pct, "Exp W%": t.pyth, "SOG against/G": t.sog_a_g, "Shot share": t.sog_share,
                         "LB share": t.lb_share, "Assists/goal": t.ast_rate, "SHG": t.shg, "Home W-L":
                         t.home_w.astype(int).astype(str) + "-" + (t.home_gp - t.home_w).astype(int).astype(str), "OT games": t.ot})
    else:
        cols = {"GA/G": t.ga_g, "SOG against/G": t.sog_a_g, "SV%": t.sv_pct, "Opp SH%": t.opp_sh_pct, "CTO/G": t.cto_g,
                "Opp TO/G": t.to_a_g, "Opp LB/G": t.lb_a_g, "BLK/G": t.blk_g, "PPG against/G": t.ppg_a_g}
        if allc:
            cols.update({"GA": t.ga, "SOG against": t.sog_a, "PIM/G": t.pim_g, "Opp PIM/G": t.pim_a_g,
                         "Opp CTO/G": t.cto_a_g, "LB share": t.lb_share, "Shot share": t.sog_share})
    out = pd.DataFrame({**base, **cols, "_t": t.team})
    if scope == "Career":
        out.insert(3, "Seasons", t.seasons)
    num = {k: NUM2 for k in out.columns if str(k).endswith("/G")}
    P.table(out, {**num, "SH%": P.PCT, "FO%": P.PCT, "W%": P.PCT, "Exp W%": P.PCT, "Shot share": P.PCT, "LB share": P.PCT,
                  "Opp SH%": P.PCT, "Assists/goal": NUM2, "SV%": SV3, "_t": None}, logo_team="_t")
    P.download(out, f"{board.lower()}_leaders_{scope}_{season if scope != 'Career' else 'career'}", key=f"lb_csv_{board}")
    st.caption(f"{span}. Career = every season since {D.season_label(D.FIRST_SEASON)} (current franchise codes). "
               "Blocked shots from 2021-22 on; opponent turnovers include the ones the team caused.")
