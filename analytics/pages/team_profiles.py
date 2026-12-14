"""Team profiles: one team's season (record, ranks, game log, roster production, splits) and its history."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME

P.init_page("", "")
c = st.columns([1, 1.6, 1.4, 2])
season = P.season_picker(container=c[0], key="tp_season")
team = P.team_picker(season, container=c[1], key=f"tp_team_{season}")
po = P.scope_picker(key="tp_scope", container=c[2])
ts = D.team_seasons(po)
lg = ts[ts.season == season]
row = lg[lg.team == team]
if row.empty:
    P.team_header(team, f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}")
    st.stop()
r = row.iloc[0]
lg = lg.assign(rank_w=lg.win_pct.rank(ascending=False, method="min"))
P.team_header(team, f"{D.season_label(season)} · {'Playoffs' if po else 'Regular season'} · {int(r.w)}-{int(r.l)} · "
              f"#{int(lg.set_index('team').rank_w[team])} of {len(lg)} by win %", kicker="Team profile")


def rank(col, low=False):
    x = lg.set_index("team")[col].rank(ascending=low, method="min")
    return f"#{int(x[team])} of {len(lg)}"


k = st.columns(6)
cards = [("Record", f"{int(r.w)}-{int(r.l)}", f"{r.win_pct:.0%} · expected {r.pyth:.0%}"),
         ("Goals for / game", f"{r.gf_g:.2f}", rank("gf_g")), ("Goals against / game", f"{r.ga_g:.2f}", rank("ga_g", True)),
         ("Shooting %", f"{r.sh_pct:.1%}", rank("sh_pct")), ("Save %", f"{r.sv_pct:.3f}", rank("sv_pct")),
         ("Loose-ball share", f"{r.lb_share:.1%}", rank("lb_share"))]
for cc, (a, b, s) in zip(k, cards):
    with cc:
        P.stat_card(a, b, sub=s)

tabs = st.tabs(["Game log", "Roster production", "Team stats & ranks", "Splits", "History"])
tg = D.team_games()
mine = tg[(tg.team == team) & (tg.season == season) & (tg.playoffs == po)].sort_values("date")
with tabs[0]:
    out = pd.DataFrame({"Date": mine.date.dt.strftime("%a %b %d").to_numpy(), " ": mine.opp.map(LOGO).to_numpy(),
                        "Opponent": [("vs " if h else "@ ") + TEAM_NAME.get(o, o) for h, o in zip(mine.home, mine.opp)],
                        "Result": [f"{'W' if w else 'L'} {int(a)}-{int(b)}{' OT' if ot else ''}" for w, a, b, ot in
                                   zip(mine.win, mine.gf, mine.ga, mine.ot)],
                        "SOG": mine.sog.to_numpy(), "SOG against": mine.sog_o.to_numpy(), "LB": mine.lb.to_numpy(),
                        "LB against": mine.lb_o.to_numpy(), "TO": mine.to.to_numpy(), "CTO": mine.cto.to_numpy(),
                        "PIM": mine.pim.to_numpy(), "PPG": mine.ppg.to_numpy(), "Record": [f"{int(w)}-{int(n - w)}" for w, n in
                                                                                     zip(mine.win.cumsum(), range(1, len(mine) + 1))]})
    ev = st.dataframe(out, hide_index=True, width="stretch", height=min(620, 35 * (len(out) + 1) + 3),
                      column_config={" ": P.LOGO_CFG}, on_select="rerun", selection_mode="single-row", key=f"tp_log_{team}_{season}_{po}")
    if ev and ev.selection and ev.selection.rows:
        gid = int(mine.game_id.iloc[ev.selection.rows[0]])
        P.link_to("game", "Open this game in Game Center", game=gid)
    if len(mine) > 1:
        d = mine.assign(n=range(1, len(mine) + 1), roll=mine.margin.rolling(4, min_periods=1).mean())
        bars = alt.Chart(d).mark_bar().encode(x=alt.X("n:O", title="Game"), y=alt.Y("margin:Q", title="Goal margin"),
                                              color=alt.condition("datum.margin > 0", alt.value(D.color(team)), alt.value("#bbb")),
                                              tooltip=["opp", "gf", "ga"])
        line = alt.Chart(d).mark_line(color="#1d1d1b").encode(x="n:O", y="roll:Q")
        st.altair_chart((bars + line).properties(height=220), width="stretch")
        st.caption("Bars: each game's margin. Line: 4-game rolling average.")
with tabs[1]:
    ps = D.player_seasons(po)
    ps = ps[(ps.season == season) & ps.team.str.split("/").apply(lambda t: team in t)]
    pg = D.player_games()
    mine_pg = pg[(pg.team == team) & (pg.season == season) & (pg.playoffs == po)]
    roster = mine_pg.groupby("player").agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"),
                                           sog=("sog", "sum"), lb=("lb", "sum"), cto=("cto", "sum"), to=("to", "sum"),
                                           pim=("pim", "sum"), pos=("pos", lambda s: s.mode().iat[0]),
                                           num=("num", "last")).reset_index()
    board, _, _ = D.ratings()
    bt = board[(board.season == season) & (board.pos != "G")].set_index("player")
    roster["GAR/g"] = roster.player.map(bt.gar_g)
    roster["name"] = roster.player.map(D.names())
    roster["_o"] = roster.pos.map(D.POS_ORDER)
    roster = roster.sort_values(["_o", "pts"], ascending=[True, False])
    out = pd.DataFrame({"#": roster.num.fillna(0).astype(int).astype(str).replace("0", ""), "Player": roster.name,
                        "Pos": roster.pos, "GP": roster.gp, "G": roster.g, "A": roster.a, "PTS": roster.pts,
                        "PTS/G": roster.pts / roster.gp, "SOG": roster.sog, "SH%": roster.g / roster.sog.where(roster.sog > 0),
                        "LB": roster.lb, "CTO": roster.cto, "TO": roster.to, "PIM": roster.pim, "GAR/g": roster["GAR/g"]})
    ev = st.dataframe(out, hide_index=True, width="stretch", height=min(700, 35 * (len(out) + 1) + 3), column_config={
        "PTS/G": st.column_config.NumberColumn(format="%.2f"), "SH%": P.PCT,
        "GAR/g": st.column_config.NumberColumn(format="%+.2f", help="Goals added per game above replacement (Player ratings)")},
        on_select="rerun", selection_mode="single-row", key=f"tp_roster_{team}_{season}_{po}")
    if ev and ev.selection and ev.selection.rows:
        pid = int(roster.player.iloc[ev.selection.rows[0]])
        P.link_to("players", f"Profile: {D.name_of(pid)}", player=pid)
    gs = D.goalie_seasons(po)
    gt = D.goalie_games()
    gt = gt[(gt.team == team) & (gt.season == season) & (gt.playoffs == po)].groupby("player").agg(
        gp=("game_id", "nunique"), min=("min", "sum"), sf=("sf", "sum"), sv=("sv", "sum"), ga=("ga", "sum"),
        w=("win", "sum"), l=("loss", "sum")).reset_index()
    if len(gt):
        st.markdown("##### Goalies")
        st.dataframe(pd.DataFrame({"Goalie": gt.player.map(D.names()), "GP": gt.gp, "W": gt.w, "L": gt.l, "MIN": gt["min"].round(0),
                                   "Shots": gt.sf, "Saves": gt.sv, "GA": gt.ga, "SV%": gt.sv / gt.sf.where(gt.sf > 0),
                                   "GAA": gt.ga / gt["min"].where(gt["min"] > 0) * 60}).sort_values("MIN", ascending=False),
                     hide_index=True, width="stretch", column_config={"SV%": st.column_config.NumberColumn(format="%.3f"),
                                                                      "GAA": st.column_config.NumberColumn(format="%.2f")})
    # production share by position
    sh = roster.groupby("pos")[["g", "a", "lb", "cto"]].sum()
    sh = (sh / sh.sum()).reindex(["F", "T", "D"]).fillna(0)
    st.caption("Share of team goals by position: " + " · ".join(f"{D.POS_NAME[p]} {sh.g[p]:.0%}" for p in sh.index)
               + " — loose balls: " + " · ".join(f"{D.POS_NAME[p]} {sh.lb[p]:.0%}" for p in sh.index))
with tabs[2]:
    METRICS = [("Goals for / game", "gf_g", False, "{:.2f}"), ("Goals against / game", "ga_g", True, "{:.2f}"),
               ("Goal difference / game", "diff_g", False, "{:+.2f}"), ("Shots on goal / game", "sog_g", False, "{:.1f}"),
               ("Shots on goal against / game", "sog_a_g", True, "{:.1f}"), ("Shot share", "sog_share", False, "{:.1%}"),
               ("Shooting %", "sh_pct", False, "{:.1%}"), ("Save %", "sv_pct", False, "{:.3f}"),
               ("Loose balls / game", "lb_g", False, "{:.1f}"), ("Loose-ball share", "lb_share", False, "{:.1%}"),
               ("Turnovers / game", "to_g", True, "{:.1f}"), ("Caused turnovers / game", "cto_g", False, "{:.1f}"),
               ("Penalty minutes / game", "pim_g", True, "{:.1f}"), ("Power-play goals / game", "pp_g", False, "{:.2f}"),
               ("Power-play goals allowed / game", "ppg_a_g", True, "{:.2f}"), ("Faceoff %", "fo_pct", False, "{:.1%}"),
               ("Assists per goal", "ast_rate", False, "{:.2f}")]
    L = lg.set_index("team")
    rows, missing = [], []
    for n, c_, low, f in METRICS:
        col = pd.to_numeric(L[c_], errors="coerce") if c_ in L else pd.Series(dtype=float)
        if col.notna().sum() == 0 or pd.isna(col.get(team)):
            missing.append(n)               # stat not recorded that season (e.g. faceoffs before box scores)
            continue
        rows.append({"Stat": n, team: f.format(col[team]), "League avg": f.format(col.mean()),
                     "Rank": f"#{int(col.rank(ascending=low, method='min')[team])} of {int(col.notna().sum())}",
                     "Best": TEAM_NAME.get(col.idxmin() if low else col.idxmax(), "")})
    out = pd.DataFrame(rows)
    st.dataframe(out, hide_index=True, width="stretch", height=35 * (len(out) + 1) + 3)
    if missing:
        st.caption("Not recorded this season: " + ", ".join(missing) + ".")
with tabs[3]:
    def split(df, name):
        if df.empty:
            return None
        return {"Split": name, "GP": len(df), "W-L": f"{int(df.win.sum())}-{int(len(df) - df.win.sum())}",
                "GF/G": df.gf.mean(), "GA/G": df.ga.mean(), "SOG/G": df.sog.mean(), "SH%": df.gf.sum() / max(df.sog.sum(), 1),
                "SV%": 1 - df.ga.sum() / max(df.sog_o.sum(), 1)}
    top_half = set(lg[lg.win_pct >= lg.win_pct.median()].team)
    rows = [split(mine[mine.home], "Home"), split(mine[~mine.home], "Away"),
            split(mine[mine.opp.isin(top_half)], "vs top half"), split(mine[~mine.opp.isin(top_half)], "vs bottom half"),
            split(mine[mine.margin.abs() <= 2], "One/two-goal games"), split(mine[mine.ot == True], "Overtime"),  # noqa: E712
            split(mine.tail(5), "Last 5")]
    sp = pd.DataFrame([x for x in rows if x])
    st.dataframe(sp, hide_index=True, width="stretch", column_config={
        "GF/G": st.column_config.NumberColumn(format="%.2f"), "GA/G": st.column_config.NumberColumn(format="%.2f"),
        "SOG/G": st.column_config.NumberColumn(format="%.1f"), "SH%": P.PCT, "SV%": st.column_config.NumberColumn(format="%.3f")})
    vs = mine.groupby("opp").agg(gp=("game_id", "size"), w=("win", "sum"), gf=("gf", "mean"), ga=("ga", "mean")).reset_index()
    st.markdown("##### By opponent")
    P.table(pd.DataFrame({"Opponent": vs.opp.map(lambda t: TEAM_NAME.get(t, t)), "GP": vs.gp,
                          "W-L": vs.w.astype(int).astype(str) + "-" + (vs.gp - vs.w).astype(int).astype(str),
                          "GF/G": vs.gf.round(2), "GA/G": vs.ga.round(2), "_t": vs.opp}), {"_t": None}, logo_team="_t")
with tabs[4]:
    h = ts[ts.team == team].sort_values("season")
    if len(h):
        hh = h.assign(label=h.season.map(D.season_label))
        ch = alt.Chart(hh).encode(x=alt.X("label:N", title=None, sort=list(hh.label)))
        st.altair_chart((ch.mark_bar(color=D.color(team), opacity=.85).encode(y=alt.Y("diff_g:Q", title="Goal difference / game"),
                                                                             tooltip=["label", "w", "l", alt.Tooltip("diff_g:Q", format="+.2f")]))
                        .properties(height=240), width="stretch")
        st.dataframe(pd.DataFrame({"Season": hh.label, "GP": hh.gp, "W": hh.w, "L": hh.l, "W%": hh.win_pct, "GF/G": hh.gf_g,
                                   "GA/G": hh.ga_g, "SH%": hh.sh_pct, "SV%": hh.sv_pct}).iloc[::-1], hide_index=True, width="stretch",
                     column_config={"W%": P.PCT, "SH%": P.PCT, "SV%": st.column_config.NumberColumn(format="%.3f"),
                                    "GF/G": st.column_config.NumberColumn(format="%.2f"), "GA/G": st.column_config.NumberColumn(format="%.2f")})
        poh = D.team_seasons(True)
        poh = poh[poh.team == team]
        st.caption(f"Playoff appearances since {D.season_label(h.season.min())}: {poh.season.nunique()} "
                   f"(record {int(poh.w.sum())}-{int(poh.l.sum())}).")
