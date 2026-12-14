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
season = P.season_picker(key="tp_season")
team = P.team_picker(season, key=f"tp_team_{season}")
po = P.scope_picker(key="tp_scope")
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


k = P.ui.flow(6, 140, key="tp_cards")
cards = [("Record", f"{int(r.w)}-{int(r.l)}", f"{r.win_pct:.0%} · expected {r.pyth:.0%}"),
         ("Goals for / game", f"{r.gf_g:.2f}", rank("gf_g")), ("Goals against / game", f"{r.ga_g:.2f}", rank("ga_g", True)),
         ("Shooting %", f"{r.sh_pct:.1%}", rank("sh_pct")), ("Save %", f"{r.sv_pct:.3f}", rank("sv_pct")),
         ("Loose-ball share", f"{r.lb_share:.1%}", rank("lb_share"))]
for cc, (a, b, s) in zip(k, cards):
    with cc:
        P.stat_card(a, b, sub=s)

tabs = st.tabs(["Game log", "Recent form", "Season trend", "Roster production", "Team stats & ranks", "Splits", "History"])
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
    P.download(out.drop(columns=" "), f"game_log_{team}_{season}", key="tp_csv_log")
    if len(mine) > 1:
        d = mine.assign(n=range(1, len(mine) + 1), roll=mine.margin.rolling(4, min_periods=1).mean())
        bars = alt.Chart(d).mark_bar().encode(x=alt.X("n:O", title="Game"), y=alt.Y("margin:Q", title="Goal margin"),
                                              color=alt.condition("datum.margin > 0", alt.value(D.color(team)), alt.value("#bbb")),
                                              tooltip=["opp", "gf", "ga"])
        line = alt.Chart(d).mark_line(color="#1d1d1b").encode(x="n:O", y="roll:Q")
        st.altair_chart((bars + line).properties(height=220), width="stretch")
        st.caption("Bars: each game's margin. Line: 4-game rolling average.")

NUM2 = st.column_config.NumberColumn(format="%.2f")
with tabs[1]:
    c = st.columns([1.4, 3])
    nwin = c[0].segmented_control("Window", ["Last 5", "Last 10"], default="Last 5", key="tp_win") or "Last 5"
    nn = int(nwin.split()[-1])
    win = mine.tail(nn)
    if win.empty:
        st.info("No games yet.")
    else:
        WCOLS = [("GF", "gf"), ("GA", "ga"), ("Margin", "margin"), ("SOG", "sog"), ("SOG against", "sog_o"), ("LB", "lb"),
                 ("LB against", "lb_o"), ("TO", "to"), ("CTO", "cto"), ("PIM", "pim"), ("PPG", "ppg"), ("PPG against", "ppg_o")]
        rows_ = pd.DataFrame({"Game": [f"{d:%b %d} {'vs' if h else '@'} {o}" for d, h, o in zip(win.date, win.home, win.opp)],
                              "Result": [f"{'W' if w else 'L'} {int(a)}-{int(b)}{' OT' if ot else ''}" for w, a, b, ot in
                                         zip(win.win, win.gf, win.ga, win.ot)],
                              **{k_: win[c_].to_numpy() for k_, c_ in WCOLS}})
        tot = {"Game": f"{nwin} total", "Result": f"{int(win.win.sum())}-{int(len(win) - win.win.sum())}",
               **{k_: win[c_].sum() for k_, c_ in WCOLS}}
        avg = {"Game": f"{nwin} average", "Result": f"{win.win.mean():.0%} won", **{k_: win[c_].mean() for k_, c_ in WCOLS}}
        sea = {"Game": "Season average", "Result": f"{mine.win.mean():.0%} won", **{k_: mine[c_].mean() for k_, c_ in WCOLS}}
        wt = pd.concat([rows_, pd.DataFrame([tot, avg, sea])], ignore_index=True)
        st.dataframe(wt, hide_index=True, width="stretch", height=35 * (len(wt) + 1) + 3,
                     column_config={k_: st.column_config.NumberColumn(format="%.1f") for k_, _ in WCOLS})
        P.download(wt, f"recent_form_{team}_{season}_{nwin}", key="tp_csv_win")
        wa = D.team_agg(win.assign(team=team), ["team"]).iloc[0]
        cmp_ = [("Record", f"{int(wa.w)}-{int(wa.l)}", f"season {int(r.w)}-{int(r.l)}"),
                ("Goals for / game", f"{wa.gf_g:.2f}", f"{wa.gf_g - r.gf_g:+.2f} vs season"),
                ("Goals against / game", f"{wa.ga_g:.2f}", f"{wa.ga_g - r.ga_g:+.2f} vs season"),
                ("Shooting %", f"{wa.sh_pct:.1%}" if pd.notna(wa.sh_pct) else "—",
                 f"{(wa.sh_pct - r.sh_pct) * 100:+.1f} pts vs season" if pd.notna(wa.sh_pct) else ""),
                ("Save %", f"{wa.sv_pct:.3f}" if pd.notna(wa.sv_pct) else "—",
                 f"{wa.sv_pct - r.sv_pct:+.3f} vs season" if pd.notna(wa.sv_pct) else ""),
                ("Loose-ball share", f"{wa.lb_share:.1%}" if pd.notna(wa.lb_share) else "—",
                 f"{(wa.lb_share - r.lb_share) * 100:+.1f} pts vs season" if pd.notna(wa.lb_share) else "")]
        kk = P.ui.flow(6, 140, key="tp_win_cards")
        for cc, (a_, b_, s_) in zip(kk, cmp_):
            with cc:
                P.stat_card(a_, b_, sub=s_)
        st.caption(f"The team's last {min(nn, len(mine))} games of {D.season_label(season)} "
                   f"({'playoffs' if po else 'regular season'}), with totals, per-game averages and the season average.")
with tabs[2]:
    TREND = {"Goal margin": ("margin", "{:+.1f}"), "Goals for": ("gf", "{:.1f}"), "Goals against": ("ga", "{:.1f}"),
             "Shots on goal": ("sog", "{:.1f}"), "Shots on goal against": ("sog_o", "{:.1f}"), "Loose balls": ("lb", "{:.1f}"),
             "Caused turnovers": ("cto", "{:.1f}"), "Turnovers": ("to", "{:.1f}"), "Penalty minutes": ("pim", "{:.1f}")}
    c = st.columns([2.4, 1.4])
    ts_stat = c[0].selectbox("Stat", list(TREND), key="tp_trend")
    roll = c[1].segmented_control("Line", ["4-game", "Season to date"], default="4-game", key="tp_trend_line") or "4-game"
    col_ = TREND[ts_stat][0]
    d = mine.dropna(subset=[col_])
    if len(d) < 2:
        st.info("Not enough games for a trend yet.")
    else:
        d = d.assign(n=range(1, len(d) + 1), label=d.date.dt.strftime("%b %d"), opp_=d.opp,
                     line=(d[col_].rolling(4, min_periods=1).mean() if roll == "4-game" else d[col_].expanding().mean()))
        lgm = tg[(tg.season == season) & (tg.playoffs == po)][col_].mean()
        pts_ = alt.Chart(d).mark_circle(size=55, color=D.color(team), opacity=.55).encode(
            x=alt.X("n:Q", title="Game"), y=alt.Y(f"{col_}:Q", title=ts_stat), tooltip=["label", "opp_", col_])
        ln = alt.Chart(d).mark_line(color=D.color(team), strokeWidth=2.5).encode(x="n:Q", y="line:Q")
        rule = alt.Chart(pd.DataFrame({"v": [lgm]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="v:Q")
        st.altair_chart((rule + pts_ + ln).properties(height=300), width="stretch")
        st.caption(f"Dots: each game. Line: {'4-game rolling' if roll == '4-game' else 'season-to-date'} average. "
                   f"Dashed: league average per team-game ({lgm:.1f}).")
        rec = mine.assign(n=range(1, len(mine) + 1), wpct=mine.win.expanding().mean())
        st.altair_chart(alt.Chart(rec).mark_area(color=D.color(team), opacity=.25, line={"color": D.color(team)}).encode(
            x=alt.X("n:Q", title="Game"), y=alt.Y("wpct:Q", title="Win % to date", axis=alt.Axis(format="%"),
                                                  scale=alt.Scale(domain=[0, 1])),
            tooltip=["n", alt.Tooltip("wpct:Q", format=".0%")]).properties(height=160), width="stretch")
with tabs[3]:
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
    P.download(out, f"roster_{team}_{season}", key="tp_csv_roster")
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
with tabs[4]:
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
    P.download(out, f"team_stats_{team}_{season}", key="tp_csv_ranks")
    if missing:
        st.caption("Not recorded this season: " + ", ".join(missing) + ".")
with tabs[5]:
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
    P.download(sp, f"splits_{team}_{season}", key="tp_csv_splits")
    vs = mine.groupby("opp").agg(gp=("game_id", "size"), w=("win", "sum"), gf=("gf", "mean"), ga=("ga", "mean")).reset_index()
    st.markdown("##### By opponent")
    P.table(pd.DataFrame({"Opponent": vs.opp.map(lambda t: TEAM_NAME.get(t, t)), "GP": vs.gp,
                          "W-L": vs.w.astype(int).astype(str) + "-" + (vs.gp - vs.w).astype(int).astype(str),
                          "GF/G": vs.gf.round(2), "GA/G": vs.ga.round(2), "_t": vs.opp}), {"_t": None}, logo_team="_t")
with tabs[6]:
    h = ts[ts.team == team].sort_values("season")
    if len(h):
        hh = h.assign(label=h.season.map(D.season_label))
        ch = alt.Chart(hh).encode(x=alt.X("label:N", title=None, sort=list(hh.label)))
        st.altair_chart((ch.mark_bar(color=D.color(team), opacity=.85).encode(y=alt.Y("diff_g:Q", title="Goal difference / game"),
                                                                             tooltip=["label", "w", "l", alt.Tooltip("diff_g:Q", format="+.2f")]))
                        .properties(height=240), width="stretch")
        hist_ = pd.DataFrame({"Season": hh.label, "GP": hh.gp, "W": hh.w, "L": hh.l, "W%": hh.win_pct, "GF/G": hh.gf_g,
                              "GA/G": hh.ga_g, "SH%": hh.sh_pct, "SV%": hh.sv_pct}).iloc[::-1]
        P.download(hist_, f"history_{team}", key="tp_csv_hist")
        st.dataframe(hist_, hide_index=True, width="stretch",
                     column_config={"W%": P.PCT, "SH%": P.PCT, "SV%": st.column_config.NumberColumn(format="%.3f"),
                                    "GF/G": st.column_config.NumberColumn(format="%.2f"), "GA/G": st.column_config.NumberColumn(format="%.2f")})
        poh = D.team_seasons(True)
        poh = poh[poh.team == team]
        st.caption(f"Playoff appearances since {D.season_label(h.season.min())}: {poh.season.nunique()} "
                   f"(record {int(poh.w.sum())}-{int(poh.l.sum())}).")
