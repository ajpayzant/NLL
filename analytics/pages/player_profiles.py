"""Player profiles: photo header, career and season numbers, game log, splits, percentile ranks against the same
position, and GAR history. Goalies get a goalie version."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME, logo

P.init_page("", "")
pl = D.players()
pg = D.player_games()
gg = D.goalie_games()
last = pd.concat([pg[["player", "date", "team"]], gg[["player", "date", "team"]]]).sort_values("date").groupby("player").tail(1).set_index("player")
cur = D.latest_completed_season()
active = set(pg[pg.season >= cur - 1].player) | set(gg[gg.season >= cur - 1].player)
ids = sorted(set(pg.player) | set(gg.player), key=lambda p: (p not in active, D.name_of(p)))

c = st.columns([2.2, 1.4, 1.4])
pre = P.selected("player")
try:
    pre = int(pre) if pre is not None else None
except ValueError:
    pre = None
if pre is None:
    ps0 = D.player_seasons()
    ps0 = ps0[ps0.season == cur]
    pre = int(ps0.sort_values("pts", ascending=False).player.iat[0]) if len(ps0) else ids[0]
only = c[1].toggle("Active players only", value=True, key="pp_active", help="Played in this season or last")
opts = [p for p in ids if (p in active or not only)]
if pre not in opts:
    opts = [pre] + opts
pid = c[0].selectbox("Player", opts, index=P.index_of(opts, pre),
                     format_func=lambda p: f"{D.name_of(p)} · {last.team.get(p, '')}", key="pp_player")
P.select("player", pid)
po = P.scope_picker(key="pp_scope", container=c[2])
is_g = pid in set(gg.player) and (pid not in set(pg.player) or gg[gg.player == pid].shape[0] > pg[pg.player == pid].shape[0])
info = pl.loc[pid] if pid in pl.index else pd.Series(dtype=object)
team_now = info.get("team_now") if isinstance(info.get("team_now"), str) else last.team.get(pid, "")
pos = "G" if is_g else (pg[pg.player == pid].pos.mode().iat[0] if (pg.player == pid).any() else "")
num = str(info.get("num") or "").strip()
num = num[:-2] if num.endswith(".0") else num
bits = [f"#{num}" if num and num.lower() != "nan" else "", TEAM_NAME.get(team_now, team_now), D.POS_NAME.get(pos, pos)]
if pd.notna(info.get("birthdate")):
    try:
        bits.append(f"age {int((pd.Timestamp.now() - pd.Timestamp(info.birthdate)).days / 365.25)}")
    except Exception:
        pass
if isinstance(info.get("height"), str):
    bits.append(info.height)
if pd.notna(info.get("shoots")) and str(info.get("shoots")).strip():
    bits.append(f"shoots {info.shoots}")
if pd.notna(info.get("draft_year")):
    try:
        bits.append(f"drafted {int(info.draft_year)}" + (f" #{int(info.draft_number)}" if pd.notna(info.get("draft_number")) else ""))
    except (TypeError, ValueError):
        pass

board, _, _ = D.ratings()
mb = board[board.player == pid].sort_values("season")
if is_g:
    games = gg[(gg.player == pid) & (gg.playoffs == po)].sort_values("date")
    gs = D.goalie_seasons(po)
    mine = gs[gs.player == pid].sort_values("season")
    tiles = [("NLL games", f"{len(gg[gg.player == pid])}", f"{len(games[games.season == cur])} this season"),
             ("Career save %", f"{mine.sv.sum() / max(mine.sf.sum(), 1):.3f}" if len(mine) else "—", f"{int(mine.w.sum())} wins" if len(mine) else ""),
             ("GAR/g", f"{mb.gar_g.iat[-1]:+.2f}" if len(mb) else "—", D.season_label(mb.season.iat[-1]) if len(mb) else "")]
else:
    games = pg[(pg.player == pid) & (pg.playoffs == po)].sort_values("date")
    ps = D.player_seasons(po)
    mine = ps[ps.player == pid].sort_values("season")
    tiles = [("NLL games", f"{len(pg[pg.player == pid])}", f"{len(games[games.season == cur])} this season"),
             ("Career points", f"{int(mine.pts.sum())}" if len(mine) else "—", f"{mine.pts.sum() / max(mine.gp.sum(), 1):.2f} per game" if len(mine) else ""),
             ("GAR/g", f"{mb.gar_g.iat[-1]:+.2f}" if len(mb) else "—", D.season_label(mb.season.iat[-1]) if len(mb) else "")]
photo = info.get("photo")
P.ui.player_header(D.name_of(pid), " · ".join(b for b in bits if b), photo if isinstance(photo, str) else None, tiles,
                   kicker="Player profile")
if team_now in LOGO:
    st.markdown(f"<div style='margin:-8px 0 8px'>{logo(team_now, 22)} <span class='note'>{TEAM_NAME.get(team_now, team_now)}</span></div>",
                unsafe_allow_html=True)
if games.empty:
    st.info(f"No {'playoff' if po else 'regular-season'} games.")
    st.stop()

seasons = sorted(games.season.unique(), reverse=True)
season = st.segmented_control("Season", seasons, default=seasons[0], format_func=D.season_label, key=f"pp_season_{pid}_{po}") or seasons[0]
sg = games[games.season == season]

if is_g:
    r = mine[mine.season == season].iloc[0]
    lgs = gs[(gs.season == season) & (gs.sf >= 150)]
    k = st.columns(6)
    for cc, (a, b, s) in zip(k, [("Games", f"{int(r.gp)}", f"{int(r.starts)} starts"), ("Record", f"{int(r.w)}-{int(r.l)}", ""),
                                 ("Save %", f"{r.sv_pct:.3f}", f"league {r.lg_sv:.3f}"), ("GAA", f"{r.gaa:.2f}", "per 60 minutes"),
                                 ("GSAA", f"{r.gsaa:+.1f}", "goals saved above average"),
                                 ("Save % rank", f"#{int((lgs.sv_pct > r.sv_pct).sum()) + 1}" if r.sf >= 150 else "—", f"of {len(lgs)} (150+ shots)")]):
        with cc:
            P.stat_card(a, b, sub=s or None)
else:
    r = mine[mine.season == season].iloc[0]
    k = st.columns(6)
    for cc, (a, b, s) in zip(k, [("Games", f"{int(r.gp)}", r.team), ("Points", f"{int(r.pts)}", f"{r.pts_g:.2f} per game"),
                                 ("Goals", f"{int(r.g)}", f"{r.g_g:.2f} per game"), ("Assists", f"{int(r.a)}", f"{r.a_g:.2f} per game"),
                                 ("Shots on goal", f"{int(r.sog)}", f"shooting {r.sh_pct:.1%}" if r.sog else ""),
                                 ("Loose balls", f"{int(r.lb)}", f"{r.lb_g:.2f} per game")]):
        with cc:
            P.stat_card(a, b, sub=s or None)

tabs = st.tabs(["Game log", "Season by season", "Chart", "Splits", "Position percentiles", "GAR"])
nm = D.names()
with tabs[0]:
    g_all = D.games().set_index("game_id")
    gx = g_all.loc[sg.game_id]
    opp = np.where(gx.home.to_numpy() == sg.team.to_numpy(), gx.away, gx.home)
    home = gx.home.to_numpy() == sg.team.to_numpy()
    tf = np.where(home, gx.hg, gx.ag)
    ta = np.where(home, gx.ag, gx.hg)
    base = {"Date": sg.date.dt.strftime("%a %b %d").to_numpy(), " ": pd.Series(opp).map(LOGO).to_numpy(),
            "Opp": [("vs " if h else "@ ") + o for h, o in zip(home, opp)],
            "Result": [f"{'W' if a > b else 'L'} {int(a)}-{int(b)}" for a, b in zip(tf, ta)]}
    if is_g:
        out = pd.DataFrame({**base, "MIN": (sg.sec / 60).round(0).to_numpy(), "Shots": sg.sf.to_numpy(), "Saves": sg.sv.to_numpy(),
                            "GA": sg.ga.to_numpy(), "SV%": (sg.sv / sg.sf.replace(0, np.nan)).to_numpy(),
                            "Dec": np.where(sg.win == 1, "W", np.where(sg.loss == 1, "L", ""))})
        cfg = {"SV%": st.column_config.NumberColumn(format="%.3f")}
    else:
        out = pd.DataFrame({**base, **{k_: sg[c_].to_numpy() for k_, c_ in [("G", "g"), ("A", "a"), ("PTS", "pts"), ("SOG", "sog"),
                                                                             ("LB", "lb"), ("TO", "to"), ("CTO", "cto"), ("BLK", "blk"),
                                                                             ("PIM", "pim"), ("PPG", "ppg")]}})
        if sg.foa.sum() > 0:
            out["FO"] = [f"{int(a)}/{int(b)}" for a, b in zip(sg.fow, sg.foa)]
        cfg = {}
    cfg[" "] = P.LOGO_CFG
    out = out.iloc[::-1]
    ev = st.dataframe(out, hide_index=True, width="stretch", height=min(620, 35 * (len(out) + 1) + 3), column_config=cfg,
                      on_select="rerun", selection_mode="single-row", key=f"pp_log_{pid}_{season}_{po}")
    if ev and ev.selection and ev.selection.rows:
        P.link_to("game", "Open this game in Game Center", game=int(sg.game_id.iloc[::-1].iloc[ev.selection.rows[0]]))
with tabs[1]:
    if is_g:
        st.dataframe(pd.DataFrame({"Season": mine.season.map(D.season_label), "Team": mine.team, "GP": mine.gp, "Starts": mine.starts,
                                   "W": mine.w, "L": mine.l, "MIN": mine["min"].round(0), "Shots": mine.sf, "Saves": mine.sv,
                                   "GA": mine.ga, "SV%": mine.sv_pct, "GAA": mine.gaa, "GSAA": mine.gsaa}).iloc[::-1],
                     hide_index=True, width="stretch", column_config={"SV%": st.column_config.NumberColumn(format="%.3f"),
                                                                      "GAA": st.column_config.NumberColumn(format="%.2f"),
                                                                      "GSAA": st.column_config.NumberColumn(format="%+.1f")})
    else:
        tot = mine[["gp", "g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim", "ppg", "shg"]].sum()
        out = pd.DataFrame({"Season": mine.season.map(D.season_label), "Team": mine.team, "Pos": mine.pos, "GP": mine.gp, "G": mine.g,
                            "A": mine.a, "PTS": mine.pts, "PTS/G": mine.pts_g, "SOG": mine.sog, "SH%": mine.sh_pct, "LB": mine.lb,
                            "TO": mine.to, "CTO": mine.cto, "BLK": mine.blk, "PIM": mine.pim, "PPG": mine.ppg}).iloc[::-1]
        out = pd.concat([out, pd.DataFrame([{"Season": "Career", "Team": "All", "Pos": "", "GP": tot.gp, "G": tot.g, "A": tot.a,
                                             "PTS": tot.pts, "PTS/G": tot.pts / max(tot.gp, 1), "SOG": tot.sog,
                                             "SH%": tot.g / max(tot.sog, 1), "LB": tot.lb, "TO": tot.to, "CTO": tot.cto,
                                             "BLK": tot.blk, "PIM": tot.pim, "PPG": tot.ppg}])], ignore_index=True)
        st.dataframe(out, hide_index=True, width="stretch", height=min(620, 35 * (len(out) + 1) + 3),
                     column_config={"PTS/G": st.column_config.NumberColumn(format="%.2f"), "SH%": P.PCT})
with tabs[2]:
    if is_g:
        STAT = {"Save %": "svp", "Saves": "sv", "Goals allowed": "ga", "Shots faced": "sf"}
        gch = games.assign(svp=games.sv / games.sf.replace(0, np.nan))
    else:
        STAT = {"Points": "pts", "Goals": "g", "Assists": "a", "Shots on goal": "sog", "Loose balls": "lb", "Caused turnovers": "cto"}
        gch = games
    s = st.segmented_control("Stat", list(STAT), default=list(STAT)[0], key=f"pp_chart_{pid}") or list(STAT)[0]
    d = gch.assign(n=range(1, len(gch) + 1), v=gch[STAT[s]], roll=gch[STAT[s]].rolling(10, min_periods=3).mean(),
                   label=gch.date.dt.strftime("%Y-%m-%d"))
    pts = alt.Chart(d).mark_circle(size=28, opacity=.45, color="#2a78d6").encode(
        x=alt.X("date:T", title=None), y=alt.Y("v:Q", title=s), tooltip=["label", "team", alt.Tooltip("v:Q", format=".3f" if s == "Save %" else ".0f")])
    line = alt.Chart(d).mark_line(color="#eb6834", strokeWidth=2.5).encode(x="date:T", y="roll:Q")
    st.altair_chart((pts + line).properties(height=320), width="stretch")
    st.caption("Dots: games. Line: 10-game rolling average (whole career, chosen game type).")
with tabs[3]:
    gx = D.games().set_index("game_id").loc[games.game_id]
    home = gx.home.to_numpy() == games.team.to_numpy()
    won = np.where(home, gx.hg > gx.ag, gx.ag > gx.hg)
    cols_ = (["sv", "ga", "sf"] if is_g else ["g", "a", "pts", "sog", "lb", "cto"])
    def sp(mask, name):
        x = games[mask]
        if x.empty:
            return None
        d = {"Split": name, "GP": len(x)}
        if is_g:
            d.update({"SV%": x.sv.sum() / max(x.sf.sum(), 1), "GA/G": x.ga.mean(), "Shots/G": x.sf.mean()})
        else:
            d.update({k_.upper() + "/G": x[k_].mean() for k_ in cols_})
        return d
    sel = games.season == season
    rows = [sp(sel, f"{D.season_label(season)}"), sp(sel & home, "Home"), sp(sel & ~home, "Away"), sp(sel & won, "Team won"),
            sp(sel & ~won, "Team lost"), sp(games.index.isin(games.tail(5).index), "Last 5 games"),
            sp(games.index.isin(games.tail(10).index), "Last 10 games"), sp(np.ones(len(games), bool), "Career")]
    st.dataframe(pd.DataFrame([r for r in rows if r]), hide_index=True, width="stretch", column_config={
        **{c_: st.column_config.NumberColumn(format="%.2f") for c_ in ["G/G", "A/G", "PTS/G", "SOG/G", "LB/G", "CTO/G", "GA/G", "Shots/G"]},
        "SV%": st.column_config.NumberColumn(format="%.3f")})
    if not is_g:
        vs = games.assign(opp=np.where(home, gx.away, gx.home)).groupby("opp").agg(gp=("game_id", "size"), pts=("pts", "mean"), g=("g", "mean")).reset_index()
        st.markdown("##### By opponent (career)")
        P.table(pd.DataFrame({"Opponent": vs.opp.map(lambda t: TEAM_NAME.get(t, t)), "GP": vs.gp, "PTS/G": vs.pts.round(2),
                              "G/G": vs.g.round(2), "_t": vs.opp}).sort_values("PTS/G", ascending=False), {"_t": None}, logo_team="_t")
with tabs[4]:
    if is_g:
        pool = gs[(gs.season == season) & (gs.sf >= 150)]
        specs = [("Save %", "sv_pct", False), ("GSAA", "gsaa", False), ("GAA", "gaa", True), ("Saves", "sv", False)]
        me = mine[mine.season == season].iloc[0]
    else:
        pool = ps[(ps.season == season) & (ps.pos == pos) & (ps.gp >= max(3, int(ps[ps.season == season].gp.max() * .4)))]
        specs = [("Points / game", "pts_g", False), ("Goals / game", "g_g", False), ("Assists / game", "a_g", False),
                 ("Shots on goal / game", "sog_g", False), ("Shooting %", "sh_pct", False), ("Loose balls / game", "lb_g", False),
                 ("Caused TOs / game", "cto_g", False), ("Turnovers / game", "to_g", True), ("PIM / game", "pim_g", True)]
        me = mine[mine.season == season].iloc[0]
    if len(pool) >= 5:
        rows = []
        for n, c_, low in specs:
            v = me[c_]
            pct = ((pool[c_] > v).mean() if low else (pool[c_] < v).mean()) * 100
            rows.append({"Stat": n, "Value": v, "Percentile": pct})
        d = pd.DataFrame(rows)
        st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Stat:N", sort=None, title=None), x=alt.X("Percentile:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Percentile:Q", scale=alt.Scale(scheme="blues", domain=[0, 100]), legend=None),
            tooltip=["Stat", alt.Tooltip("Value:Q", format=".3f"), alt.Tooltip("Percentile:Q", format=".0f")]).properties(height=34 * len(d) + 20),
            width="stretch")
        st.caption(f"Percentile among {len(pool)} {'goalies (150+ shots)' if is_g else D.POS_NAME[pos].lower() + 's'} in "
                   f"{D.season_label(season)} (100 = best; turnovers and PIM count fewer as better).")
    else:
        st.info("Not enough players at the position this season to rank against.")
with tabs[5]:
    if len(mb):
        st.altair_chart(alt.Chart(mb.assign(label=mb.season.map(D.season_label))).mark_bar(color="#2a78d6").encode(
            x=alt.X("label:N", title=None, sort=list(mb.season.map(D.season_label))), y=alt.Y("gar_g:Q", title="GAR per game"),
            tooltip=["label", "gp", alt.Tooltip("gar_g:Q", format="+.2f"), alt.Tooltip("gar:Q", format="+.1f")]).properties(height=260),
            width="stretch")
        st.caption("Goals added per game above a replacement player at his position (see Player ratings → How it works).")
        P.link_to("ratings", "Player ratings")
    else:
        st.info("No rating.")
