"""NLL projections: Slate · Game · Props · Lineups · Player · Trends | Standings · Playoffs · Player totals · Teams |
Leaders · Team stats · Results | History · How it works.

    streamlit run projections_app.py

Every game is simulated from the active lineups: the team's last dressed lineup minus Out/Doubtful players on the
NLL injury report (or the players who actually dressed, for finished games), plus any saved overrides.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "projections"))
st.set_page_config(page_title="NLL Projections", page_icon="data:image/png;base64," + __import__("base64").b64encode((Path(__file__).resolve().parent / "assets" / "nll_icon.png").read_bytes()).decode(), layout="wide")
sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: E402
from nll.freshness import ensure_fresh  # noqa: E402
ensure_fresh(Path(__file__).resolve().parent)   # new library code after a push (see nll/freshness.py)
import core as C  # noqa: E402
import ui
import propgrade  # noqa: E402
import gametabs  # noqa: E402
from core import (ACT, COLOR, LONG, LONG_POS, MUTED, PROJ, SHORT, american, esc, fresh, ge, odds_mode,  # noqa: E402
                  pct_cols, team_name)
from core import LOGO_COL  # noqa: E402

C.setup()


def sidebar_common(odds=True, past=False):
    if odds:
        C.odds_toggle()
    if past:
        C.past_toggle()
    C.sidebar_status()


# ================================================================ TODAY
def page_slate():
    day = C.pick_day()
    sidebar_common(past=True)
    games = C.schedule()
    games = games[games.date == pd.Timestamp(day)]
    ui.header(f"Slate · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=C.day_kicker(day),
              sub=f"{len(games)} game{'s' * (len(games) != 1)} · every dressed player, simulated {C.N_SIMS:,} times",
              meta=fresh())
    if games.empty:
        st.info("No games on this date.")
        return
    prs = []
    cards = []
    for r, pr in C.day_projections(day):
        prs.append(pr)
        t = f"{r.away} @ {r.home} · {ui.et(r.start, '%I:%M %p ET').lstrip('0')}"
        if any(pr["lineups"][x]["source"] == "override" for x in (r.home, r.away)):
            t += " · your lineup"
        right = f"Final {int(r.ag)}–{int(r.hg)}" if r.final else ""
        cards.append((int(r.nll_id), C.board_html(pr, small=True, title=t, right=right)))
    for i in range(0, len(cards), 2):
        cols = ui.flow(2, 520, key=f"slate{i}")
        for c, (gid, h) in zip(cols, cards[i:i + 2]):
            with c:
                st.html(ui.CSS + C.BOARD_CSS + h)
                if st.button("Open game", key=f"open_{gid}", type="tertiary", icon=":material/arrow_forward:"):
                    st.session_state[f"game_{day}"] = gid
                    st.switch_page(PAGES["game"])
    p = pd.concat([x["players"] for x in prs], ignore_index=True)
    tab_p, tab_g = st.tabs(["Players", "Goalies"])
    with tab_p:
        c1, c2, c3 = st.columns([2, 1.6, 1.2])
        teams = c1.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="sl_teams")
        pos = c2.multiselect("Position", ["F", "T", "D"], placeholder="All", key="sl_pos")
        search = c3.text_input("Find player", placeholder="Name", key="sl_find")
        view = C.view_picker("slate_view")
        t = C.player_table(p)
        t = t[t.Team.isin(teams)] if teams else t
        t = t[t.Pos.isin(pos)] if pos else t
        if search:
            t = t[t.Player.str.contains(search, case=False, na=False)]
        t = t.sort_values(C.VIEWS[view][0], ascending=False)
        C.show(t, view, height=min(760, ui.fit_height(len(t))))
        st.caption(f"{len(t)} players · click a column header to sort · oX.5 = true probability of the over (no margin).")
        st.download_button("Download all columns (CSV)", t.drop(columns="player").to_csv(index=False),
                           f"nll_projections_{day}.csv", "text/csv")
    with tab_g:
        goalie_table(p)


def goalie_table(p: pd.DataFrame):
    g = p[p.Pos == "G"]
    if g.empty:
        st.info("No goalies projected.")
        return
    rows = []
    for r in g.itertuples():
        lad = r.sv_lad if isinstance(r.sv_lad, list) else (json.loads(r.sv_lad) if isinstance(r.sv_lad, str) else None)
        if not lad:
            continue
        line = float(np.argmin([abs(x - 0.5) for x in lad]) + 0.5)
        po = ge(lad, int(line + 0.5))
        d = {"Team": r.Team, "Goalie": r.Player, "Vs": r.Opp, "Save % rating": r.sv_pct, "Proj saves": r.sv,
             "Proj GA": r.ga, "Shots faced": r.sf, "Line": line, "Over": po, "Under": 1 - po}
        for k in (-4, -2, 2, 4):
            d[f"Over line {k:+d}"] = ge(lad, int(line + 0.5 + k))
        rows.append(d)
    t = pd.DataFrame(rows)
    pc = ["Over", "Under"] + [c for c in t.columns if c.startswith("Over line")]
    t, cfg = pct_cols(t, pc)
    cfg |= {"Save % rating": st.column_config.NumberColumn(format="%.3f"),
            "Proj saves": st.column_config.NumberColumn(format="%.1f"), "Proj GA": st.column_config.NumberColumn(format="%.1f"),
            "Shots faced": st.column_config.NumberColumn(format="%.1f"), "Line": st.column_config.NumberColumn(format="%.1f")}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Saves = opponent shots on goal − goals allowed, from the same simulation as the game lines. Line = the "
               "half-point line closest to 50/50. Change the starter or his save % on Lineups.")


def team_panel(team: str, pr: dict, side: str):
    lu = pr["lineups"][team]
    p = pr["players"]
    tp = p[p.Team == team]
    st.html(f"<div style='display:flex;align-items:center;gap:10px;font-size:1.35rem;font-weight:700;margin:4px 0 2px'>"
            f"{C.logo(team, 34)}{esc(team_name(team))}</div>")
    pills = ui.pill(C.LINEUP_SOURCE.get(lu["source"], lu["source"]), "amber" if lu["source"] == "override" else "grey")
    pills += ui.pill(f"G {lu['goalie_name']} · {lu['goalie_sv']:.3f}")
    if lu.get("att_adj") or lu.get("def_adj"):
        pills += ui.pill("Team adjustments", "amber")
    st.markdown(pills, unsafe_allow_html=True)
    notes = []
    if lu.get("removed"):
        notes.append("Out: " + ", ".join(lu["removed"]))
    if lu.get("filled"):
        notes.append("In: " + ", ".join(lu["filled"]))
    q = [i["player"] for i in lu.get("injuries", []) if str(i.get("status", "")).lower() == "questionable"]
    if q:
        notes.append("Questionable (playing): " + ", ".join(q))
    if notes:
        st.caption(" · ".join(notes))
    a, b, c, d = st.columns(4)
    mu = pr["mu_h"] if side == "home" else pr["mu_a"]
    a.metric("Goals", f"{mu:.1f}", help="Projected regulation goals")
    b.metric("Shots", f"{pr['team'][side]['sog']:.0f}")
    c.metric("Loose balls", f"{tp.lb.sum():.0f}")
    d.metric("Dressed", f"{lu['n']}", help="Runners dressed (goalie separate)")


def actual_box(game_id) -> tuple[pd.DataFrame, pd.DataFrame]:
    T = C.tables()
    return (T["player_games"][T["player_games"].game_id == game_id], T["goalie_games"][T["goalie_games"].game_id == game_id])


def page_game():
    day = C.pick_day()
    row, home, away, neutral = C.pick_game(day)
    sidebar_common(past=True)
    pr = C.project(day, row, home, away, neutral)
    p = pr["players"]
    sub = ui.et(row.start) if row is not None else f"Custom matchup on {day}" + (" · neutral site" if neutral else "")
    if row is not None and row.final:
        sub += f" · Final: {away} {int(row.ag)} – {home} {int(row.hg)}" + (" (OT)" if (row.period or 4) > 4 else "")
    if row is not None and row.phase == "PO":
        sub += f" · playoffs ({row['round'] if 'round' in row else ''})"
    if row is not None and isinstance(row.venue, str):
        sub += f" · {row.venue}"
    ui.header(f"{team_name(away)} @ {team_name(home)}", kicker="Game", sub=esc(sub), meta=fresh())
    st.html(ui.CSS + C.BOARD_CSS + C.matchup_banner(away, home, pr, row) + C.board_html(pr))
    with st.expander("Alternate totals, spreads and team totals"):
        C.alt_lines(pr)
    left, right = ui.flow(2, 380, gap="large", key="gpanels")
    with left:
        team_panel(away, pr, "away")
    with right:
        team_panel(home, pr, "home")
    st.divider()
    team = st.segmented_control("Team", [away, home], default=away, key=f"gv_{day}_{home}_{away}", format_func=team_name,
                                help="Which team the Players table and Edit lineup tab show") or away
    names = ["Players", "Goalies", "Quarters & goal scorer", "Same-game parlay", "Correlations", "Chart",
             "Projected vs actual", "Box score", "Matchup history", "Line history", "BOSS export", "Edit lineup"]
    tabs = dict(zip(names, st.tabs(names, key="game_tab", on_change="rerun")))   # lazy: only the open tab runs
    gkey = f"{day}_{home}_{away}_{row.nll_id if row is not None else 'c'}"
    with tabs["Players"]:
        if tabs["Players"].open:
            view = C.view_picker("game_view")
            t = C.player_table(p[p.Team == team])
            C.show(t, view, height=ui.fit_height(len(t)))
            st.caption("oX.5 = true probability of the over · change who plays and player ratings on Edit lineup.")
    with tabs["Goalies"]:
        if tabs["Goalies"].open:
            goalie_table(p)
    with tabs["Quarters & goal scorer"]:
        if tabs["Quarters & goal scorer"].open:
            gametabs.periods_tab(pr)
    with tabs["Same-game parlay"]:
        if tabs["Same-game parlay"].open:
            gametabs.sgp_tab(C.project_draws(day, row, home, away, neutral)["draws"], pr, gkey)
    with tabs["Correlations"]:
        if tabs["Correlations"].open:
            gametabs.corr_tab(C.project_draws(day, row, home, away, neutral)["draws"], pr, gkey)
    with tabs["Chart"]:
        if tabs["Chart"].open:
            stat = st.segmented_control("Stat", ["pts", "g", "a", "sog", "lb", "cto", "fow"], format_func=lambda s: SHORT[s],
                                        default="pts", key="g_stat") or "pts"
            ch = p[p.Pos != "G"][["Team", "Player", "Pos", stat]].rename(columns={stat: "val"}).nlargest(20, "val")
            ch = ch[ch.val > 0.01]
            import altair as alt
            bar = alt.Chart(ch).mark_bar(cornerRadiusEnd=3, height=14).encode(
                y=alt.Y("Player:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
                x=alt.X("val:Q", title=f"Projected {LONG[stat].lower()}"),
                color=alt.Color("Team:N", scale=alt.Scale(domain=[away, home], range=[COLOR.get(away, ACT), COLOR.get(home, PROJ)]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Player", "Team", "Pos", alt.Tooltip("val:Q", title=SHORT[stat], format=".2f")])
            text = bar.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("val:Q", format=".2f"), color=alt.value(MUTED))
            st.altair_chart((bar + text).properties(height=20 * len(ch) + 50), width="stretch")
            st.caption("Top 20 in the game, both teams.")
    with tabs["Projected vs actual"]:
        if tabs["Projected vs actual"].open:
            if row is None or not row.final or pd.isna(row.game_id):
                st.info("Shown once the game is final.")
            else:
                proj_vs_actual(pr, int(row.game_id), row)
    with tabs["Box score"]:
        if tabs["Box score"].open:
            if row is None or not row.final or pd.isna(row.game_id):
                st.info("Shown once the game is final.")
            else:
                box_score(int(row.game_id), home, away)
    with tabs["Matchup history"]:
        if tabs["Matchup history"].open:
            matchup_history(home, away)
    with tabs["Line history"]:
        if tabs["Line history"].open:
            gametabs.history_tab(row, pr)
    with tabs["BOSS export"]:
        if tabs["BOSS export"].open:
            gid = int(row.nll_id) if row is not None else None
            gametabs.boss_tab(C.project_draws(day, row, home, away, neutral)["draws"], pr, day, gid)
    with tabs["Edit lineup"]:
        if tabs["Edit lineup"].open:
            lineup_editor(day, row, team, pr, compact=True)


def proj_vs_actual(pr, game_id, row):
    p = pr["players"]
    box, gbox = actual_box(game_id)
    a, b, c = st.columns(3)
    mk = pr["markets"]
    hw = row.hg > row.ag
    a.metric("Model winner", f"{(row.home if mk['p_home'] > .5 else row.away)} {max(mk['p_home'], 1 - mk['p_home']):.0%}",
             delta="correct" if (mk["p_home"] > .5) == hw else "wrong", delta_color="normal" if (mk["p_home"] > .5) == hw else "inverse")
    b.metric("Total", f"{int(row.hg + row.ag)} (proj {mk['exp_total']:.1f})")
    c.metric("Margin (home)", f"{int(row.hg - row.ag):+d} (proj {mk['exp_margin']:+.1f})")
    stats = ["pts", "g", "a", "sog", "lb", "cto", "fow"]
    act = box.set_index("player")
    sk = p[p.Pos != "G"].copy()
    cmp = sk[["Team", "Pos", "Player", "player"] + stats].copy()
    for s in stats:
        cmp[f"{SHORT[s]} act"] = cmp.player.map(pd.to_numeric(act[s], errors="coerce"))
    cmp = cmp.rename(columns={s: f"{SHORT[s]} proj" for s in stats})
    cols = ["Team", "Pos", "Player"] + [f"{SHORT[s]} {k}" for s in stats for k in ("proj", "act")]
    missing = box[~box.player.isin(sk.player)]
    st.dataframe(cmp[cols], hide_index=True, width="stretch", height=ui.fit_height(len(cmp)),
                 column_config={c: st.column_config.NumberColumn(format="%.1f" if c.endswith("proj") else "%d") for c in cols[3:]})
    src = pr["lineups"][pr["home"]]["source"]
    st.caption("Projection made with games before this date" + (" and the players who dressed." if src == "actual" else
               " and the lineup the model projected (switch in the sidebar)."))
    if len(missing):
        nm = C.tables()["players"].set_index("player").name
        st.caption("Dressed but not in the projected lineup: " + ", ".join(nm.get(x, str(x)) for x in missing.player))
    g = p[p.Pos == "G"]
    if len(g):
        ga = gbox.set_index("player")
        st.dataframe(pd.DataFrame({"Team": g.Team, "Goalie": g.Player, "Proj saves": g.sv.round(1),
                                   "Saves": g.player.map(ga.sv), "Proj GA": g.ga.round(1), "GA": g.player.map(ga.ga)}),
                     hide_index=True, width="stretch")


def box_score(game_id, home, away):
    T = C.tables()
    nm = T["players"].set_index("player").name
    gl = C.lake("goals")
    gl = gl[gl.game_id == game_id].copy()
    pn = C.lake("penalties")
    pn = pn[pn.game_id == game_id]
    box, gbox = actual_box(game_id)
    if len(gl):
        q = gl.groupby(["q", "team"]).size().unstack(fill_value=0).reindex(columns=[away, home], fill_value=0)
        q.index = [{1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}.get(i, "OT") for i in q.index]
        qt = q.T
        qt["Total"] = qt.sum(axis=1)
        st.dataframe(qt.reset_index(names="Team"), hide_index=True)
    c1, c2 = ui.flow(2, 520, key=f"box{game_id}")
    for col, t in ((c1, away), (c2, home)):
        with col:
            st.html(f"<div style='display:flex;align-items:center;gap:8px;font-weight:700;font-size:1.1rem'>"
                    f"{C.logo(t, 26)}{esc(team_name(t))}</div>")
            b = box[box.team == t].copy()
            b["Player"] = b.player.map(nm)
            b = b.sort_values(["pts", "g"], ascending=False)
            st.dataframe(b[["Player", "pos", "g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim"]].rename(
                columns={"pos": "Pos", "g": "G", "a": "A", "pts": "PTS", "sog": "SOG", "lb": "LB", "to": "TO",
                         "cto": "CTO", "blk": "BLK", "pim": "PIM"}), hide_index=True, width="stretch",
                height=ui.fit_height(len(b)))
            gb = gbox[gbox.team == t].copy()
            gb["Goalie"] = gb.player.map(nm)
            gb["MIN"] = (gb.sec.fillna(0) / 60).round(0).astype(int)
            gb["SV%"] = (gb.sv / gb.sf.replace(0, np.nan)).round(3)
            st.dataframe(gb[["Goalie", "MIN", "sf", "sv", "ga", "SV%"]].rename(columns={"sf": "SA", "sv": "SV", "ga": "GA"}),
                         hide_index=True, width="stretch")
    if len(gl):
        with st.expander("Scoring summary"):
            gl["Scorer"] = gl.scorer.map(nm)
            gl["Assists"] = [", ".join(nm.get(x, "") for x in (a1, a2) if pd.notna(x)) for a1, a2 in zip(gl.a1, gl.a2)]
            gl["Type"] = np.select([gl.pp.fillna(False), gl.sh.fillna(False), gl.en.fillna(False)], ["PP", "SH", "EN"], "")
            gl["Q"] = gl.q.map(lambda x: f"Q{x}" if x <= 4 else "OT")
            st.dataframe(gl[["Q", "time", "team", "Scorer", "Assists", "Type"]].rename(columns={"time": "Time", "team": "Team"}),
                         hide_index=True, width="stretch")
    if len(pn):
        with st.expander("Penalties"):
            pn = pn.assign(Player=pn.player.map(nm), Q=pn.q.map(lambda x: f"Q{x}" if x <= 4 else "OT"))
            st.dataframe(pn[["Q", "time", "team", "Player", "type", "minutes"]].rename(
                columns={"time": "Time", "team": "Team", "type": "Penalty", "minutes": "Min"}), hide_index=True, width="stretch")


def matchup_history(home, away):
    g = C.tables()["games"]
    m = g[((g.home == home) & (g.away == away)) | ((g.home == away) & (g.away == home))].sort_values("date", ascending=False)
    if m.empty:
        st.info("These teams haven't met since 2006.")
        return
    recent = m[m.season >= m.season.max() - 3]
    w_h = int(((recent.home == home) & (recent.hg > recent.ag)).sum() + ((recent.away == home) & (recent.ag > recent.hg)).sum())
    a, b, c = st.columns(3)
    a.metric(f"{home} record vs {away} (last 4 seasons)", f"{w_h}-{len(recent) - w_h}")
    gf = np.where(recent.home == home, recent.hg, recent.ag).mean()
    ga = np.where(recent.home == home, recent.ag, recent.hg).mean()
    b.metric("Avg score", f"{home} {gf:.1f} – {ga:.1f} {away}")
    c.metric("Avg total", f"{(recent.hg + recent.ag).mean():.1f}")
    st.dataframe(pd.DataFrame({"Date": m.date.dt.strftime("%Y-%m-%d"), "Season": m.season.map(lambda s: f"{s - 1}-{str(s)[2:]}"),
                               "Game": m.away + " @ " + m.home,
                               "Score": m.ag.astype(str) + " – " + m.hg.astype(str) + np.where(m.ot, " OT", ""),
                               "Playoffs": np.where(m.playoffs, "✓", "")}).head(30), hide_index=True, width="stretch")
    st.caption("Context only: head-to-head results don't feed the model beyond each team's ratings.")


# ---------------------------------------------------------------- lineup editor (Game > Edit lineup, Lineups page)
OVERRIDE_HELP = """
**You change the model's inputs, not its answers.** Every projection starts from *ratings*: what a player does per
game against an average opponent, and how good each team and goalie is. The model then applies tonight's opponent,
its goalie and defence, and home floor to turn those ratings into tonight's numbers.

**Roster:** who dresses (tick **Dressed**), and the starting goalie. A normal NLL game sheet dresses 16-17 runners
and two goalies. The default is the team's last game, minus players listed Out or Doubtful on the NLL injury report,
refilled from the roster at the same position.

**Player ratings** (per game, in real units), only the ones that drive a box-lacrosse role:
- **Shots/G** and **Shooting %**: goals per game = shots × shooting %. Finishing barely repeats year to year, so
  the model pulls it hard toward the position average; raise it only with a reason.
- **Assists/G**: his share of the team's assists.
- **LB/G** (loose balls), **CTO/G** (caused turnovers): transition and defence work.
- **Goalie save %**: moves his saves and how many goals the opponent scores (league average shown).

**Team strength**: goals the team scores and allows per game against an average team on a neutral floor, with the
model's value next to each. Raise goals scored by 1 = one more goal for this team tonight; lower goals allowed by 1 =
one fewer for the opponent. Use it for what ratings can't see (travel, a system change, a hot streak you trust).

Goals and assists are shared: the team scores what its ratings say, and a higher scoring rating gives that player a
bigger share. **Save** stores the changes (shared gist on the cloud app, this computer locally); they drive every
page. Changes on this page apply to the team's games from this date on; season-long changes live in Season › Teams.
"""


RATING_COLS = (("Shots/G", "sog", 1), ("Shooting %", "shp", 100), ("Assists/G", "a", 1), ("LB/G", "lb", 1),
               ("CTO/G", "cto", 1))
RATING_LAB = {"sog": ("shots/G", "{:.2f}", 1), "shp": ("shooting", "{:.1f}%", 100), "a": ("assists/G", "{:.2f}", 1),
              "lb": ("LB/G", "{:.2f}", 1), "cto": ("CTO/G", "{:.2f}", 1)}


def _inj_map(day, team) -> dict:
    from nll.lineups import latest_injuries
    li = latest_injuries(C.tables()["injuries"], pd.Timestamp(day))
    return {int(x.player_id): x.status for x in li[li.team == team].itertuples() if pd.notna(x.player_id)}


def lineup_changes(team: str, ov: dict, c, pool_ids) -> list[tuple[str, str, callable]]:
    """(kind, text, undo(ov)) for every saved change that touches this team's game."""
    tov = (ov.get("teams") or {}).get(team) or {}
    nm = lambda p: c.names.get(int(p), str(p))  # noqa: E731
    out = []

    def rm_list(key, pid):
        def f(o):
            t = o.setdefault("teams", {}).setdefault(team, {})
            t[key] = [x for x in t.get(key, []) if int(x) != int(pid)]
        return f
    for p in tov.get("add", []):
        out.append(("Added", nm(p), rm_list("add", p)))
    for p in tov.get("scratch", []):
        out.append(("Not dressing", nm(p), rm_list("scratch", p)))
    for p, v in (tov.get("pos") or {}).items():
        def f(o, p=p):
            o["teams"][team]["pos"].pop(p, None)
        out.append(("Position", f"{nm(p)} plays {C.LONG_POS.get(v, v).lower()}", f))
    if tov.get("goalie"):
        out.append(("Goalie", f"{nm(tov['goalie'])} starts", lambda o: o["teams"][team].pop("goalie", None)))
    gs = ov.get("goalie_sv") or {}
    for g, v in gs.items():
        if c.T["goalie_games"].pipe(lambda x: (x.player == int(g)) & (x.team == team)).any() or int(g) == tov.get("goalie"):
            def f(o, g=g):
                o["goalie_sv"].pop(g, None)
            out.append(("Goalie", f"{nm(g)} save % {float(v):.3f}", f))
    if tov.get("att") or tov.get("def"):
        def f(o):
            o["teams"][team].pop("att", None)
            o["teams"][team].pop("def", None)
        bits = ([f"goals scored {float(tov['att']):+.1f}"] if tov.get("att") else []) + \
               ([f"goals allowed {float(tov['def']):+.1f}"] if tov.get("def") else [])
        out.append(("Team strength", "this game: " + ", ".join(bits) + " vs the model", f))
    pov = ov.get("players") or {}
    for p in pool_ids:
        d = pov.get(str(int(p)))
        if not d:
            continue
        txt = ", ".join(f"{RATING_LAB[k][0]} {RATING_LAB[k][1].format(float(v) * RATING_LAB[k][2])}" for k, v in d.items()
                        if k in RATING_LAB)

        def f(o, p=p):
            o["players"].pop(str(int(p)), None)
        out.append(("Rating", f"{nm(p)}: {txt}", f))
    return out


def lineup_editor(day: str, row, team: str, pr: dict, compact: bool = False):
    c = C.ctx(day)
    T = C.tables()
    ov = json.loads(json.dumps(C.overrides()))
    tov = ov.setdefault("teams", {}).setdefault(team, {})
    with st.expander("How lineups and ratings work", icon=":material/help:"):
        st.markdown(OVERRIDE_HELP)
    base = c.lineup(team, {}, None, False)
    cur = pr["lineups"][team]
    dressed_now = set(pr["players"][(pr["players"].Team == team) & (pr["players"].Pos != "G")].player)
    ro = c._roster(ov)
    ro = ro[ro.team == team]
    pool = list(dict.fromkeys(list(dressed_now) + [int(p) for p in ro[ro.pos != "G"].player.dropna()]
                              + [int(p) for p in tov.get("add", [])]))
    pos_ov = {int(k): v for k, v in (tov.get("pos") or {}).items()}
    season_pos = (ov.get("season") or {}).get("pos") or {}
    r = c.runner_table(pool, season_pos)
    natural = r.pos.to_dict()
    pov = ov.setdefault("players", {})
    inj = _inj_map(day, team)
    pts_tonight = pr["players"].set_index("player").pts
    t = pd.DataFrame({
        "Dressed": [p in dressed_now for p in pool], "Player": r["name"].to_numpy(),
        "Plays as": [pos_ov.get(p, natural.get(p, "T")) for p in pool], "Usual": [natural.get(p, "T") for p in pool],
        "Status": [inj.get(p, "") for p in pool],
        "Shots/G": [pov.get(str(p), {}).get("sog", round(r.sog[p], 2)) for p in pool],
        "Shooting %": [round(100 * pov.get(str(p), {}).get("shp", r.shp[p]), 1) for p in pool],
        "Assists/G": [pov.get(str(p), {}).get("a", round(r.a[p], 2)) for p in pool],
        "LB/G": [pov.get(str(p), {}).get("lb", round(r.lb[p], 2)) for p in pool],
        "CTO/G": [pov.get(str(p), {}).get("cto", round(r.cto[p], 2)) for p in pool],
        "Model pts/G": [round(r.pts[p], 2) for p in pool],
        "Tonight pts": [f"{pts_tonight[p]:.2f}" if p in pts_tonight.index and pd.notna(pts_tonight.get(p)) else "—"
                        for p in pool],
        "GP (4 yrs)": [int(r.gp[p]) if pd.notna(r.gp.get(p)) else 0 for p in pool]}, index=pool)
    t = t.sort_values(["Dressed", "Plays as", "Model pts/G"], ascending=[False, True, False],
                      key=lambda s_: s_.map(C.POS_ORDER) if s_.name == "Plays as" else s_)
    st.markdown("#### Make changes")
    rs_n = len(reserve_list(team))
    changes = lineup_changes(team, ov, c, pool)
    tab_r, tab_g, tab_t, tab_c, tab_h = st.tabs(["Roster & player ratings", "Starting goalie", "Team strength",
                                                 f"Changes ({len(changes)})", f"Hold outs & reserve ({rs_n})"])
    with tab_r:
        full = st.toggle("Show every rating", value=False, key=f"lu_full_{team}_{day}",
                         help="Off: dress / scratch, position and the headline ratings. On: every rating the model uses.")
        if not full:
            t = t.drop(columns=["LB/G", "CTO/G", "GP (4 yrs)"])
        st.caption("Tick **Dress** to dress or scratch, pick where he **plays** tonight, or edit a rating to override "
                   "the model for this player (applies to every game). Press Save to apply.")
        idx = _player_index(C.ver())
        with st.form(f"lu_form_{team}_{day}", border=False):
            ed = st.data_editor(t, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(t))),
                                disabled=[x for x in ["Player", "Usual", "Status", "Model pts/G", "Tonight pts", "GP (4 yrs)"]
                                          if x in t],
                                column_config={
                                    "Dressed": st.column_config.CheckboxColumn("Dress", width=76, pinned=True),
                                    "Player": st.column_config.TextColumn(pinned=True, width=150),
                                    "Plays as": st.column_config.SelectboxColumn(
                                        "Plays as", options=["F", "T", "D"], required=True, width=80,
                                        help="Where he plays tonight. His own rates still lead; the position sets the "
                                             "starting point for players with few games. " + C.POS_HELP),
                                    "Usual": st.column_config.TextColumn(width=55, help="Where he has played"),
                                    "Shots/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=20.0),
                                    "Shooting %": st.column_config.NumberColumn(format="%.1f", min_value=0.0, max_value=60.0),
                                    "Assists/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=8.0),
                                    "LB/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=15.0),
                                    "CTO/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=5.0),
                                    "Tonight pts": st.column_config.TextColumn(help="This game's projection with current saved changes (— = not dressed)"),
                                    "Model pts/G": st.column_config.NumberColumn(help="Rating against an average opponent"),
                                    "Status": st.column_config.TextColumn(width=105, help="Latest NLL injury report")},
                                key=f"ed_{team}_{day}")
            cand = idx[(idx.last_date >= pd.Timestamp("2022-01-01")) & (idx.pos != "G") & ~idx.index.isin(pool)]
            own = cand[cand.team_now == team].sort_values("name")
            rest = cand[cand.team_now.notna() & (cand.team_now != team)].sort_values("name")
            fa = cand[cand.team_now.isna()].sort_values("name")
            opts = list(own.index) + list(rest.index) + list(fa.index)
            add = st.multiselect("Add players", opts, key=f"lu_add_{team}_{day}",
                                 format_func=lambda i: f"{cand.name[i]} · {cand.pos[i] if isinstance(cand.pos[i], str) else 'T'} · "
                                                       f"{cand.team_now[i] if isinstance(cand.team_now[i], str) else 'no team'}",
                                 placeholder=f"Search: {team_name(team)} first, then the league and free agents")
            go = st.form_submit_button("Save roster & ratings", type="primary", icon=":material/save:")
        st.caption(f"Dressed runners: **{int(ed.Dressed.sum())}** (typical 16-17).")
        hurt = [p for p in dressed_now if str(inj.get(p, "")).lower() in ("out", "doubtful", "injured reserve", "suspended")]
        b1, b2 = st.columns(2)
        bench = b1.button(f"Make injured inactive ({len(hurt)})", key=f"lu_inj_{team}_{day}", disabled=not hurt,
                          icon=":material/personal_injury:", width="stretch",
                          help="Scratch every dressed player listed Out, Doubtful, IR or suspended on the injury report")
        reset_top = b2.button(f"Reset {team} to the model", key=f"reset_top_{team}_{day}", icon=":material/restart_alt:",
                              width="stretch", disabled=not changes)
        if go:
            ed.index = t.index
            want = set(int(p) for p in ed.index[ed.Dressed]) | set(int(p) for p in add)
            auto = set(base["runners"])
            tov["scratch"] = sorted(int(p) for p in auto - want)
            tov["add"] = sorted(int(p) for p in want - auto)
            pv = {}
            for p in ed.index:
                v = ed.loc[p, "Plays as"]
                if v != natural.get(p) and int(p) in want:
                    pv[str(int(p))] = v
            tov["pos"] = pv
            for p in ed.index:
                d = {}
                for col, key, scale in RATING_COLS:
                    if col not in ed:
                        if key in pov.get(str(p), {}):
                            d[key] = pov[str(p)][key]          # hidden column: keep an existing override
                        continue
                    model = float(r.loc[p, key]) * scale
                    v = float(ed.loc[p, col])
                    if abs(v - round(model, 2 if scale == 1 else 1)) > 1e-6:
                        d[key] = v / scale
                if d:
                    pov[str(p)] = d
                else:
                    pov.pop(str(p), None)
            C.save_overrides(ov, f"{team} lineup saved")
            st.rerun()
        if bench:
            tov["scratch"] = sorted(set(int(p) for p in tov.get("scratch", [])) | set(p for p in hurt if p in base["runners"]))
            tov["add"] = [p for p in tov.get("add", []) if int(p) not in hurt]
            C.save_overrides(ov, f"{len(hurt)} injured {team} players inactive")
            st.rerun()
        if reset_top:
            _reset_team(ov, team, pool, ro)
    with tab_g:
        gks = [int(x) for x in ro[ro.pos == "G"].player.dropna()]
        gks = sorted(set(gks) | ({cur["goalie"]} if cur.get("goalie") else set()), key=lambda g: -c.GR.sv.get(g, 0))
        if not gks:
            st.info("No goalies on the roster.")
        else:
            gv = ov.setdefault("goalie_sv", {})
            lab = {g: f"{c.names.get(g, g)} · rating {c.GR.sv.get(g, c.lg - .01):.3f} · {int(c.GR.gp.get(g, 0) or 0)} GP"
                   for g in gks}
            with st.form(f"g_form_{team}_{day}", border=False):
                gsel = st.selectbox("Starting goalie", gks, index=gks.index(cur["goalie"]) if cur.get("goalie") in gks else 0,
                                    format_func=lab.get)
                curv = float(gv.get(str(gsel), c.GR.sv.get(gsel, c.lg - .01)))
                newv = st.number_input(f"Save % rating (league average {c.lg:.3f}; model {c.GR.sv.get(gsel, c.lg - .01):.3f})",
                                       0.700, 0.860, curv, 0.001, format="%.3f")
                go = st.form_submit_button("Save goalie", type="primary", icon=":material/save:")
            if go:
                if gsel != base["goalie"]:
                    tov["goalie"] = int(gsel)
                else:
                    tov.pop("goalie", None)
                if abs(newv - c.GR.sv.get(gsel, c.lg - .01)) > 5e-4:
                    gv[str(gsel)] = round(newv, 3)
                else:
                    gv.pop(str(gsel), None)
                C.save_overrides(ov, f"{team} goalie saved")
                st.rerun()
            st.caption("Save % barely repeats year to year (r 0.21), so the model rating is heavily pulled toward league "
                       "average. Every 0.010 of save % is worth about half a goal against.")
    with tab_t:
        team_strength_form(c, ov, team, scope="game", key=f"{team}_{day}")
    with tab_c:
        if not changes:
            st.caption("The model's lineup and ratings: nothing changed for this team.")
        for i, (kind, txt, undo) in enumerate(changes):
            a_, b_ = st.columns([5, 1])
            a_.markdown(ui.pill(kind, "green" if kind == "Added" else "amber") + esc(txt), unsafe_allow_html=True)
            if b_.button("Undo", key=f"lu_undo_{team}_{day}_{i}"):
                undo(ov)
                C.save_overrides(ov, f"Undid: {txt}")
                st.rerun()
        if cur.get("removed") or cur.get("filled"):
            st.caption("Automatic (not your changes): " + " · ".join(
                x for x in [("out " + ", ".join(cur["removed"])) if cur.get("removed") else "",
                            ("in " + ", ".join(cur["filled"])) if cur.get("filled") else ""] if x))
    with tab_h:
        sov = ov.setdefault("season", {})
        if rs_n:
            reserve_editor(team, c, ov, sov)
        else:
            st.info(f"No {team_name(team)} players on the hold out, injured reserve, protected or suspended lists.")
    if st.button(f"Reset {team_name(team)} to the model", key=f"reset_{team}_{day}", icon=":material/restart_alt:",
                 help="Removes this team's dress/scratch changes, positions, goalie choice, team strength and player rating edits"):
        _reset_team(ov, team, pool, ro)


def _reset_team(ov, team, pool, ro):
    ov["teams"].pop(team, None)
    for p in pool:
        ov.get("players", {}).pop(str(p), None)
    for g in [int(x) for x in ro[ro.pos == "G"].player.dropna()]:
        ov.get("goalie_sv", {}).pop(str(g), None)
    C.save_overrides(ov, f"{team} reset")
    st.rerun()


def team_strength_form(c, ov: dict, team: str, scope: str, key: str):
    """Absolute goals scored / allowed per game vs an average team (neutral floor), model value shown alongside.
    Stored as goals added to the model (att / def); scope 'game' = this team's games from this date, 'season' =
    season overrides (also apply to every game)."""
    store = (ov.setdefault("teams", {}).setdefault(team, {}) if scope == "game"
             else ov.setdefault("season", {}).setdefault("team", {}).setdefault(team, {}))
    base_gf, base_ga = c.team_strength(team, ov, "none" if scope == "season" else "season")
    att0, def0 = float(store.get("att", 0) or 0), float(store.get("def", 0) or 0)
    lab = "model" if scope == "season" else "model incl. season changes"
    with st.form(f"ts_{scope}_{key}", border=scope == "season"):
        if scope == "season":
            st.markdown("**Team strength** (per game vs an average team, neutral floor)")
        a1, a2 = st.columns(2)
        gf = a1.number_input("Goals scored per game", 4.0, 20.0, round(base_gf + att0, 2), 0.1, format="%.2f",
                             key=f"ts_gf_{scope}_{key}")
        a1.caption(f"{lab.capitalize()} {base_gf:.2f}" + (f" · yours {att0:+.2f}" if att0 else ""))
        ga = a2.number_input("Goals allowed per game", 4.0, 20.0, round(base_ga + def0, 2), 0.1, format="%.2f",
                             key=f"ts_ga_{scope}_{key}", help="Lower is better")
        a2.caption(f"{lab.capitalize()} {base_ga:.2f}" + (f" · yours {def0:+.2f}" if def0 else ""))
        go = st.form_submit_button("Save team strength", type="primary", icon=":material/save:")
    st.caption("Against the league's other teams with their model lineups, this team's current lineup and goalie. "
               "Changing goals scored by +1 adds one goal to this team's expected score in every game it applies to; "
               "goals allowed −1 takes one off the opponent's.")
    if go:
        da, dd = round(gf - base_gf, 2), round(ga - base_ga, 2)
        store["att"] = da if abs(da) >= 0.01 else 0
        store["def"] = dd if abs(dd) >= 0.01 else 0
        C.save_overrides(ov, f"{team} team strength saved")
        st.rerun()


LU_CSS = """<style>
.lu-sum {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:2px 0 14px;}
.lu-sum .k {border:1px solid var(--line); border-radius:10px; padding:9px 12px; background:var(--card);}
.lu-sum .k .l {font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2);}
.lu-sum .k .v {font-size:1.12rem; font-weight:700; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.lu-sum .k .s {font-size:.74rem; color:var(--ink2); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.lu-sum .k.warn {border-color:var(--amber-line); background:var(--amber-bg);}
.lu-sum .k.edit {border-color:var(--pill-line); background:var(--pill-bg);}
.lu-depth {display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-bottom:6px;}
.lu-col {border:1px solid var(--line); border-radius:10px; background:var(--card); overflow:hidden;}
.lu-col h5 {margin:0; padding:7px 12px; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2);
  background:var(--surf); border-bottom:1px solid var(--line); display:flex; justify-content:space-between;}
.lu-col .r {display:flex; align-items:center; gap:8px; padding:5px 12px; border-bottom:1px solid var(--line2); font-size:.86rem;}
.lu-col .r:last-child {border-bottom:none;}
.lu-col .r .n {flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--ink);}
.lu-col .r .x {font-variant-numeric:tabular-nums; color:var(--ink2); font-size:.8rem;}
.lu-col .r .tag {font-size:.66rem; font-weight:650; padding:1px 6px; border-radius:999px; border:1px solid var(--line);
  color:var(--ink2); background:var(--grey-bg);}
.lu-col .r .tag.inj {color:var(--amber-ink); background:var(--amber-bg); border-color:var(--amber-line);}
.lu-col .r .tag.ov {color:var(--pill-ink); background:var(--pill-bg); border-color:var(--pill-line);}
.lu-col .r .tag.new {color:var(--green-ink); background:var(--green-bg); border-color:var(--green-line);}
.lu-col .empty {padding:8px 12px; font-size:.82rem; color:var(--ink2);}
</style>"""


def _lu_row(name, right="", tags=()):
    t = "".join(f'<span class="tag {k}">{esc(v)}</span>' for k, v in tags)
    return f'<div class="r"><span class="n">{esc(name)}</span>{t}<span class="x">{esc(right)}</span></div>'


def lineup_overview(day, team, pr, c, ov):
    """Summary tiles + depth chart (dressed by position, plus who is out) for one team."""
    cur = pr["lineups"][team]
    P = pr["players"][pr["players"].Team == team]
    run = P[P.Pos != "G"]
    tov = (ov.get("teams") or {}).get(team) or {}
    pov = ov.get("players") or {}
    from nll.lineups import latest_injuries
    li = latest_injuries(C.tables()["injuries"], pd.Timestamp(day))
    inj = {int(x.player_id): x.status for x in li[li.team == team].itertuples() if pd.notna(x.player_id)}
    xg = pr["mu_h"] if team == pr["home"] else pr["mu_a"]
    n_ov = len(tov.get("scratch") or []) + len(tov.get("add") or []) + sum(str(p) in pov for p in run.player) \
        + bool(tov.get("goalie")) + bool(tov.get("att")) + bool(tov.get("def"))
    cnt = run.Pos.value_counts()
    gsv = cur.get("goalie_sv")
    tiles = [
        ("Lineup", C.LINEUP_SOURCE.get(cur["source"], cur["source"]).split(",")[0],
         f"last game {cur['last_date']}" if cur.get("last_date") else "", "edit" if cur["source"] == "override" else ""),
        ("Dressed", f"{len(run)} runners", f"{cnt.get('F', 0)} F · {cnt.get('T', 0)} T · {cnt.get('D', 0)} D",
         "warn" if not 15 <= len(run) <= 18 else ""),
        ("Goalie", cur.get("goalie_name") or "?", f"save % rating {gsv:.3f}" if gsv else "", "edit" if tov.get("goalie") else ""),
        ("Projected goals", f"{xg:.1f}", f"vs {team_name(pr['away'] if team == pr['home'] else pr['home'])}", ""),
        ("Your changes", str(n_ov) if n_ov else "None", "saved overrides for this team" if n_ov else "pure model",
         "edit" if n_ov else ""),
    ]
    html_ = '<div class="lu-sum">' + "".join(
        f'<div class="k {k}"><div class="l">{esc(a)}</div><div class="v">{esc(b)}</div><div class="s">{esc(s_)}</div></div>'
        for a, b, s_, k in tiles) + "</div>"
    cols = []
    for pos, lab in (("F", "Forwards"), ("T", "Transition"), ("D", "Defence")):
        q = run[run.Pos == pos].sort_values("pts", ascending=False)
        rows = "".join(_lu_row(r.Player, f"{r.pts:.1f} pts",
                               ([("inj", inj[r.player])] if r.player in inj else [])
                               + ([("ov", "edited")] if str(r.player) in pov else [])
                               + ([("new", "added")] if r.player in (tov.get("add") or []) else []))
                       for r in q.itertuples()) or '<div class="empty">None dressed</div>'
        cols.append(f'<div class="lu-col"><h5><span>{lab}</span><span>{len(q)}</span></h5>{rows}</div>')
    # out: scratched by you, injured not dressed, reserve lists
    out = []
    dressed = set(run.player)
    for p in tov.get("scratch") or []:
        out.append(_lu_row(c.names.get(p, "?"), "", [("ov", "scratched")]))
    for p, stt in inj.items():
        if p not in dressed and p not in (tov.get("scratch") or []):
            out.append(_lu_row(c.names.get(p, "?"), "", [("inj", stt)]))
    for r in reserve_list(team).itertuples():
        act = ((ov.get("season") or {}).get("activate") or {}).get(str(int(r.player))) == team
        out.append(_lu_row(r.name, "", [("new" if act else "", "activated" if act else r.list)]))
    cols.append(f'<div class="lu-col"><h5><span>Not dressing</span><span>{len(out)}</span></h5>'
                f'{"".join(out) or "<div class=empty>Nobody listed</div>"}</div>')
    st.html(ui.CSS + LU_CSS + html_ + '<div class="lu-depth">' + "".join(cols) + "</div>")


def page_lineups():
    day = C.pick_day()
    row, home, away, neutral = C.pick_game(day)
    sidebar_common(past=True)
    pr = C.project(day, row, home, away, neutral, n_sims=4000)
    ui.header(f"Lineups · {team_name(away)} @ {team_name(home)}", kicker=C.day_kicker(day),
              sub="Who dresses, the starting goalie and the ratings behind the projections. Saved changes drive every page.",
              meta=ui.pill("Saved to: " + ("shared gist" if C.store.backend() == "gist" else "this computer"), "grey"))
    if C.store.on_cloud() and C.store.backend() != "gist":
        st.warning("Saved overrides on Streamlit Cloud need the `gist_id` and `github_token` secrets, otherwise they are "
                   "lost when the app restarts.")
    st.html(ui.CSS + C.BOARD_CSS + C.matchup_banner(away, home, pr, row))
    side = st.segmented_control("Team", [away, home], default=away, key=f"lu_side_{day}_{home}_{away}",
                                format_func=lambda t: f"{team_name(t)} ({'away' if t == away else 'home'})"
                                + ("  ✎" if pr["lineups"][t]["source"] == "override" else ""),
                                label_visibility="collapsed") or away
    c = C.ctx(day)
    ov = json.loads(json.dumps(C.overrides()))
    lineup_overview(day, side, pr, c, ov)
    lineup_editor(day, row, side, pr)
    st.caption("Lineups simulates 4,000 times for speed; Game, Slate and Props use 10,000.")


# ---------------------------------------------------------------- Props
def page_props():
    day = C.pick_day()
    sidebar_common(past=True)
    ui.header(f"Props · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=C.day_kicker(day),
              sub="Every player on the date for one stat: balanced line, true over / under and every oX.5 line",
              meta=fresh())
    prs = C.day_projections(day)
    if not prs:
        st.info("No games on this date.")
        return
    p = pd.concat([pr["players"] for _, pr in prs], ignore_index=True)
    stats = ["pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow", "sv"]
    stat = st.segmented_control("Stat", stats, format_func=lambda s: LONG[s], default="pts", key="pp_stat") or "pts"
    c1, c2, c3 = st.columns([2, 1.6, 1.2])
    teams = c1.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="pp_teams")
    pos = c2.multiselect("Position", ["F", "T", "D"], placeholder="All", key="pp_pos", disabled=stat == "sv")
    search = c3.text_input("Find player", placeholder="Name", key="pp_find")
    q = p[p.Pos == "G"] if stat == "sv" else p[p.Pos != "G"]
    if teams:
        q = q[q.Team.isin(teams)]
    if pos and stat != "sv":
        q = q[q.Pos.isin(pos)]
    if search:
        q = q[q.Player.str.contains(search, case=False, na=False)]
    rows = []
    sh = SHORT[stat]
    for r in q.itertuples():
        lad = getattr(r, f"{stat}_lad", None)
        lad = json.loads(lad) if isinstance(lad, str) else (list(lad) if isinstance(lad, (list, np.ndarray)) else None)
        mean = getattr(r, stat)
        if not isinstance(lad, list) or not lad or not mean or mean < 0.03:
            continue
        line = float(np.argmin([abs(x - 0.5) for x in lad]) + 0.5) if max(lad) >= 0.5 else 0.5
        po = ge(lad, int(line + 0.5))
        d = {"Team": r.Team, "Pos": r.Pos, "Player": r.Player, "Vs": r.Opp, "Proj": mean, "Line": line, "Over": po,
             "Under": 1 - po}
        if stat == "fow":
            d["Draws"] = r.foa
            d["FO%"] = r.fo_pct * 100
        ks = range(1, 9) if stat in ("g", "a", "cto", "to", "pim") else (range(2, 12) if stat == "pts" else
             (range(2, 13) if stat in ("sog", "lb") else (range(3, 21) if stat == "fow" else range(30, 52, 2))))
        for k in ks:
            d[f"o{k - .5:g} {sh}"] = ge(lad, k)
        rows.append(d)
    if not rows:
        st.info("No players." if stat != "fow" else "No faceoff takers dressed on this date.")
        return
    t = pd.DataFrame(rows).sort_values("Proj", ascending=False)
    ladder = [c for c in t.columns if c.startswith("o") and c.endswith(f" {sh}")]
    t = t[[c for c in t.columns if c not in ladder] + [c for c in ladder if 0.01 <= t[c].max() and t[c].min() <= 0.99]]
    ladder = [c for c in t.columns if c.startswith("o") and c.endswith(f" {sh}")]
    t, cfg = pct_cols(t, ["Over", "Under"] + ladder)
    for c in ladder:
        cfg[c]["help"] = f"True probability of the over on {c.split()[0][1:]} {LONG[stat].lower()}"
    cfg |= {"Proj": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Line": st.column_config.NumberColumn(format="o%.1f", width="small", help="Balanced line: the half-point line closest to 50/50"),
            "Draws": st.column_config.NumberColumn(format="%.1f", width="small", help="Projected faceoffs taken"),
            "FO%": st.column_config.NumberColumn(format="%.1f", width="small", help="Projected win % vs tonight's opposing taker"),
            "Player": st.column_config.TextColumn(pinned=True, width=160)}
    st.dataframe(t, hide_index=True, width="stretch", height=min(800, ui.fit_height(len(t))), column_config=cfg)
    note = (" Faceoff wins: dressed faceoff takers only; draws follow the simulated score (one opens each quarter and "
            "follows every goal), each won by his FO% against the opposing taker's." if stat == "fow" else
            " Team goals, assists and shots are split over the dressed lineup, so props agree with the game lines.")
    st.caption(f"{len(t)} players · Line = half-point line closest to 50/50 · oX.5 = true probability of the over "
               f"(no margin).{note}")
    st.download_button("Download (CSV)", t.to_csv(index=False), f"nll_props_{stat}_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Player
@st.cache_data(show_spinner=False)
def _player_index(v: str) -> pd.DataFrame:
    T = C._tables(v)
    pl = T["players"].set_index("player")
    pg, gg = T["player_games"], T["goalie_games"]
    last = pd.concat([pg[["player", "team", "date"]], gg[["player", "team", "date"]]]).sort_values("date").drop_duplicates("player", keep="last").set_index("player")
    n = pd.concat([pg[["player", "game_id"]], gg[["player", "game_id"]]]).groupby("player").size()
    df = pd.DataFrame({"name": pl.name, "pos": pl.pos, "team_now": pl.team_now, "photo": pl.get("photo"),
                       "num": pl.get("num"), "height": pl.get("height"), "birthdate": pl.birthdate,
                       "last_team": last.team.reindex(pl.index), "last_date": last.date.reindex(pl.index),
                       "gp": n.reindex(pl.index).fillna(0).astype(int)})
    return df[df.gp > 0]


def page_player():
    day = C.pick_day()
    sidebar_common(past=True)
    idx = _player_index(C.ver())
    prs = C.day_projections(day)
    slate = pd.concat([pr["players"].assign(home=r.home, away=r.away, nll_id=r.nll_id) for r, pr in prs], ignore_index=True) if prs else pd.DataFrame()
    on = list(slate.sort_values(["Team", "Pos"]).player) if len(slate) else []
    cur = idx[idx.team_now.notna() & ~idx.index.isin(on)].sort_values("name").index.tolist()
    rest = idx[idx.team_now.isna() & (idx.last_date >= pd.Timestamp("2016-01-01"))].sort_values("name").index.tolist()
    opts = [p for p in on if p in idx.index] + cur + rest
    lab = {p: f"{idx.name.get(p, p)} · {idx.pos.get(p, '')} · {idx.team_now.get(p) if isinstance(idx.team_now.get(p), str) else (idx.last_team.get(p, '') or '') + ' (former)'}"
           + ("" if p in on else " · no game") for p in opts}
    default = st.session_state.get("pl_pid") or (int(slate[slate.Pos != "G"].sort_values("pts", ascending=False).player.iloc[0]) if len(slate) else opts[0])
    pid = st.sidebar.selectbox("Player", opts, index=opts.index(default) if default in opts else 0, format_func=lab.get,
                               help="Players in the date's games first; type to search")
    st.session_state["pl_pid"] = pid
    T = C.tables()
    me = idx.loc[pid]
    pos = me.pos if isinstance(me.pos, str) else "T"
    goalie = pos == "G"
    # listed position can disagree with the box scores (a goalie who only ever dressed as a runner, ...):
    # use the table that actually has the player's games
    if goalie and not (T["goalie_games"].player == pid).any() and (T["player_games"].player == pid).any():
        goalie, pos = False, "T"
    H = (T["goalie_games"] if goalie else T["player_games"])
    h = H[(H.player == pid)].sort_values("date")
    hb = h[h.date < pd.Timestamp(day)]
    row = slate[slate.player == pid].iloc[0] if pid in on else None
    team = me.team_now if isinstance(me.team_now, str) else me.last_team
    age = None
    if isinstance(me.birthdate, str):
        age = int((pd.Timestamp(day) - pd.Timestamp(me.birthdate)).days // 365.25)
    bits = [f"#{me.num}" if isinstance(me.num, str) and me.num else None, team_name(team) if isinstance(me.team_now, str) else f"last played for {team_name(team)}",
            LONG_POS.get(pos, pos), f"age {age}" if age else None, me.height if isinstance(me.height, str) and me.height else None]
    tiles = []
    if row is not None:
        opp = row.away if row.Team == row.home else row.home
        tiles.append((f"{pd.Timestamp(day):%a %b %d}", f"{'vs' if row.Team == row.home else '@'} {opp}", ""))
    else:
        tiles.append((f"{pd.Timestamp(day):%a %b %d}", "No game", ""))
    cs = h[h.season == C.CURRENT_SEASON]
    tiles.append(("NLL games", str(len(h)), f"{len(cs)} this season"))
    c = C.ctx(day)
    if goalie:
        tiles.append(("Save % rating", f"{c.GR.sv.get(pid, c.lg - .01):.3f}", f"league {c.lg:.3f}"))
    else:
        rr = c.RR.loc[pid] if pid in c.RR.index else None
        if rr is not None:
            tiles.append(("Model pts/G", f"{rr.pts:.2f}", f"{rr.g:.2f} G · {rr.a:.2f} A"))
    ui.player_header(me["name"], " · ".join(b for b in bits if b), me.photo if isinstance(me.photo, str) else None, tiles,
                     badge=C.logo(me.team_now, 18) if isinstance(me.get("team_now"), str) else "")

    if row is not None:
        st.markdown("#### Matchup projection")
        if goalie:
            k = st.columns(4)
            k[0].metric("Saves", f"{row.sv:.1f}")
            k[1].metric("Goals allowed", f"{row.ga:.1f}")
            k[2].metric("Shots faced", f"{row.sf:.1f}")
            k[3].metric("Save % rating", f"{row.sv_pct:.3f}")
            lad = row.sv_lad if isinstance(row.sv_lad, list) else json.loads(row.sv_lad)
            ks = list(range(int(max(row.sv - 10, 1)), int(row.sv + 11), 2))
            lt = pd.DataFrame([{f"o{k - .5:g}": ge(lad, k) for k in ks}])
        else:
            k = st.columns(6)
            for i, s in enumerate(["pts", "g", "a", "sog", "lb", "cto"]):
                last10 = hb[s].tail(10).mean() if len(hb) else np.nan
                k[i].metric(LONG[s], f"{row[s]:.2f}", delta=f"{row[s] - last10:+.2f} vs last 10" if pd.notna(last10) else None,
                            delta_color="off")
            rungs = {"pts": (3, 5, 7, 9), "g": (1, 2, 3, 4), "a": (2, 3, 4, 6), "sog": (4, 6, 8, 10)}
            if isinstance(row.get("fow_lad"), (list, np.ndarray, str)):
                fb = int(max(row.fow - 3, 1))
                rungs["fow"] = (fb, fb + 2, fb + 4, fb + 6)
            lt = None
            for col, (s_, ks) in zip(ui.flow(len(rungs), 200, key="pladder"), rungs.items()):
                t_ = pd.DataFrame({LONG[s_]: [f"o{k - .5:g} {SHORT[s_]}" for k in ks], "Chance": [ge(row[f"{s_}_lad"], k) for k in ks]})
                t_, cfg_ = pct_cols(t_, ["Chance"])
                col.dataframe(t_, hide_index=True, width="stretch", column_config=cfg_, height=ui.fit_height(len(t_)))
        if lt is not None:
            lt, cfg = pct_cols(lt, list(lt.columns))
            st.dataframe(lt, hide_index=True, width="stretch", column_config=cfg)
        prop_lines(row, hb, goalie)

    stats = ["sv", "ga", "sf"] if goalie else ["pts", "g", "a", "sog", "lb", "cto", "to", "pim"]
    t1, t2, t3, t4 = st.tabs(["Game log", "Season by season", "Chart", "Splits"])
    g = T["games"].set_index("game_id")
    with t1:
        lg = h.sort_values("date", ascending=False).head(60).copy()
        lg["Opp"] = [(g.away.get(x) if g.home.get(x) == tm else g.home.get(x)) for x, tm in zip(lg.game_id, lg.team)]
        lg["H/A"] = ["vs" if g.home.get(x) == tm else "@" for x, tm in zip(lg.game_id, lg.team)]
        lg["Result"] = [(lambda hg, ag, home: ("W " if (hg > ag) == home else "L ") + (f"{hg}-{ag}" if home else f"{ag}-{hg}"))(
            g.hg.get(x), g.ag.get(x), g.home.get(x) == tm) for x, tm in zip(lg.game_id, lg.team)]
        cols = ["date", "team", "H/A", "Opp", "Result"] + stats
        if goalie:
            lg["SV%"] = (lg.sv / lg.sf.replace(0, np.nan)).round(3)
            lg["MIN"] = (lg.sec.fillna(0) / 60).round(0)
            cols += ["SV%", "MIN"]
        out = lg[cols].rename(columns={"date": "Date", "team": "Team", **{s: SHORT.get(s, s.upper()) for s in stats}})
        out["Date"] = pd.to_datetime(out.Date).dt.strftime("%Y-%m-%d")
        st.dataframe(out, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(out))))
    with t2:
        if goalie:
            ss = h.groupby(["season", "playoffs"]).agg(GP=("game_id", "nunique"), W=("win", "sum"), SA=("sf", "sum"), SV=("sv", "sum"),
                                                       GA=("ga", "sum"), MIN=("sec", lambda x: x.sum() / 60)).reset_index()
            ss["SV%"] = (ss.SV / ss.SA).round(3)
            ss["GAA"] = (ss.GA / ss.MIN * 60).round(2)
        else:
            ss = h.groupby(["season", "playoffs"]).agg(Team=("team", "last"), GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"),
                                                       PTS=("pts", "sum"), SOG=("sog", "sum"), LB=("lb", "sum"), CTO=("cto", "sum"),
                                                       TO=("to", "sum"), PIM=("pim", "sum")).reset_index()
            ss["PTS/G"] = (ss.PTS / ss.GP).round(2)
            ss["Sh%"] = (100 * ss.G / ss.SOG.replace(0, np.nan)).round(1)
        ss["Season"] = ss.season.astype(int).map(lambda s: f"{s - 1}-{str(s)[2:]}").astype(str) + np.where(ss.playoffs.astype(bool), " playoffs", "")
        if ss.empty:
            st.info("No NLL games on record for this player.")
        else:
          st.dataframe(ss.drop(columns=["season", "playoffs"]).iloc[::-1][["Season"] + [c for c in ss.columns if c not in ("season", "playoffs", "Season")]],
                     hide_index=True, width="stretch")
    with t3:
        import altair as alt
        s = st.segmented_control("Stat", stats, format_func=lambda x: SHORT.get(x, x), default=stats[0], key="pl_chart") or stats[0]
        d = h.tail(30).reset_index(drop=True)
        d["game"] = d.date.dt.strftime("%b %d '%y")
        d["roll"] = d[s].rolling(5, min_periods=1).mean()
        base = alt.Chart(d).encode(x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)))
        bars = base.mark_bar(color=PROJ, opacity=.75).encode(y=alt.Y(f"{s}:Q", title=LONG.get(s, s)),
                                                             tooltip=["game", alt.Tooltip(f"{s}:Q", title=SHORT.get(s, s))])
        line = base.mark_line(color=ACT, strokeWidth=2.5).encode(y="roll:Q")
        layers = bars + line
        if row is not None and s in row.index and pd.notna(row[s]):
            layers += alt.Chart(pd.DataFrame({"y": [row[s]]})).mark_rule(strokeDash=[5, 4], color=MUTED).encode(y="y:Q")
        st.altair_chart(layers.properties(height=300), width="stretch")
        st.caption("Last 30 games · orange = 5-game average · dashed = tonight's projection")
    with t4:
        if goalie or h.empty:
            st.info("Splits for runners.")
        else:
            x = h[~h.playoffs].copy()
            x["home"] = [g.home.get(i) == t for i, t in zip(x.game_id, x.team)]
            x["win"] = [((g.hg.get(i) > g.ag.get(i)) == hm) for i, hm in zip(x.game_id, x.home)]
            sp = []
            for name, m in [("Home", x.home), ("Away", ~x.home), ("Team won", x.win), ("Team lost", ~x.win),
                            ("This season", x.season == C.CURRENT_SEASON), ("Last season", x.season == C.CURRENT_SEASON - 1),
                            ("Last 10", x.index.isin(x.tail(10).index))]:
                y = x[m]
                if len(y):
                    sp.append({"Split": name, "GP": len(y), **{SHORT[s]: y[s].mean() for s in ["pts", "g", "a", "sog", "lb", "cto"]}})
            st.dataframe(pd.DataFrame(sp), hide_index=True, width="stretch",
                         column_config={SHORT[s]: st.column_config.NumberColumn(format="%.2f") for s in ["pts", "g", "a", "sog", "lb", "cto"]})


def prop_lines(row, hb: pd.DataFrame, goalie: bool):
    """Each stat's balanced oX.5 line (and one either side), true over / under, and how often he cleared it."""
    st.markdown("#### Prop lines and hit rates")
    stats = ["sv", "ga"] if goalie else ["pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow"]
    reg = hb[~hb.playoffs] if "playoffs" in hb else hb
    wins = [("Last 5", reg.tail(5)), ("Last 10", reg.tail(10)), ("This season", reg[reg.season == C.CURRENT_SEASON])]
    rows = []
    for s_ in stats:
        lad = row.get(f"{s_}_lad")
        lad = json.loads(lad) if isinstance(lad, str) else (list(lad) if isinstance(lad, (list, np.ndarray)) else None)
        if not lad or (row.get(s_) or 0) < 0.05:
            continue
        line = C.M.balanced_line(lad)
        for ln in (line - 1, line, line + 1):
            if ln < 0.5:
                continue
            po = ge(lad, int(ln + 0.5))
            if ln != line and not 0.04 < po < 0.96:
                continue
            d = {"Line": f"o{ln:g} {SHORT[s_]}" + (" · balanced" if ln == line else ""), "Proj": row.get(s_),
                 "Over": american(po), "Under": american(1 - po), "Model": po}
            for w, x in wins:
                v = pd.to_numeric(x[s_], errors="coerce").dropna() if s_ in x and len(x) else pd.Series(dtype=float)
                if s_ == "fow" and len(v):
                    v = v[pd.to_numeric(x.loc[v.index, "foa"], errors="coerce") > 0]
                d[f"{w}"] = (v > ln).mean() if len(v) else np.nan
                d[f"{w} GP"] = len(v)
            rows.append(d)
    if not rows:
        st.caption("No priced props for this player tonight.")
        return
    t = pd.DataFrame(rows)
    pc = ["Model"] + [w for w, _ in wins]
    t[pc] = (t[pc] * 100).round()
    cfg = {"Line": st.column_config.TextColumn(pinned=True, width=150),
           "Proj": st.column_config.NumberColumn(format="%.2f", width="small"),
           "Over": st.column_config.TextColumn(width=60, help="True odds of the over (no margin)"),
           "Under": st.column_config.TextColumn(width=60, help="True odds of the under (no margin)"),
           **{c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=90) for c in pc},
           **{f"{w} GP": st.column_config.NumberColumn("GP", width=40) for w, _ in wins}}
    st.dataframe(t, hide_index=True, width="stretch", height=ui.fit_height(len(t)), column_config=cfg)
    st.caption("Model = the model's true chance of the over tonight. The other columns: how often he went over that line "
               "in his last 5, last 10 and this season's regular-season games before this date (GP = games).")


# ---------------------------------------------------------------- Trends
HIT = {"Points": ("pts", 4.5), "Goals": ("g", 1.5), "Assists": ("a", 2.5), "Shots on goal": ("sog", 5.5),
       "Loose balls": ("lb", 4.5), "Caused TOs": ("cto", 0.5), "Faceoff wins": ("fow", 9.5)}


def page_trends():
    import trends as TR
    day = C.pick_day()
    sidebar_common(past=True)
    ui.header(f"Trends · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=C.day_kicker(day),
              sub="Form, rare streaks, hit rates, matchups, milestones and team form for the date's players, next to "
                  "tonight's projection. Context only: nothing here changes a projection.", meta=fresh())
    prs = C.day_projections(day)
    if not prs:
        st.info("No games on this date.")
        return
    p = pd.concat([pr["players"] for _, pr in prs], ignore_index=True)
    p = p[p.Pos != "G"]
    T = C.tables()
    pg = T["player_games"]
    g = T["games"]
    opp_of = g.set_index("game_id")
    allh = pg[(pg.date < pd.Timestamp(day)) & pg.player.isin(p.player)].sort_values("date")
    allh = allh.assign(opp=[(opp_of.away.get(x) if opp_of.home.get(x) == t else opp_of.home.get(x))
                            for x, t in zip(allh.game_id, allh.team)])
    hist = allh[~allh.playoffs]
    season = C.CURRENT_SEASON
    opp = {}
    for r, pr in prs:
        opp[r.home] = (r.away, True)
        opp[r.away] = (r.home, False)

    def tonight(team) -> str:
        o = opp.get(team)
        return f"{'vs' if o and o[1] else '@'} {o[0]}" if o else ""
    games = [r for r, _ in prs]
    glab = {f"{r.away} @ {r.home}": {r.away, r.home} for r in games}
    c1, c2, _ = st.columns([2, 2, 3])
    sel = c1.multiselect("Game", list(glab), key="tr_games", placeholder="All games")
    teams = set().union(*(glab[x] for x in sel)) if sel else set(opp)
    tsel = c2.multiselect("Team", sorted(teams), key="tr_teams", placeholder="All teams")
    teams = set(tsel) if tsel else teams
    pp = p[p.Team.isin(teams)]
    names = ["Overview", "Hot & cold", "Streaks", "Hit rates", "Matchups", "Milestones", "Team form"]
    tabs = dict(zip(names, st.tabs(names, key="trends_tab", on_change="rerun")))
    with tabs["Overview"]:
        if tabs["Overview"].open:
            trends_overview(pp, hist, tonight)
    with tabs["Hot & cold"]:
        if tabs["Hot & cold"].open:
            fm = TR.form(hist, pp)
            depth = st.toggle("Include depth and defensive players", value=False, key="tr_depth",
                              help=f"Off: only players who usually score {TR.REGULAR_PTS:g}+ points a game.")
            fm = fm if depth or fm.empty else fm[fm.b_pts >= TR.REGULAR_PTS]
            if fm.empty:
                st.info("Not enough games yet.")
            else:
                def table(x):
                    st.dataframe(pd.DataFrame({
                        "Player": x.Player, "Team": x.Team, "Pos": x.Pos, "Tonight": x.Team.map(tonight),
                        f"Last {TR.FORM_N} PTS": x.log, "PTS now": x.r_pts, "PTS usual": x.b_pts, "Shots now": x.r_sog,
                        "Shots usual": x.b_sog, "Form": x.heat, "Proj PTS": x.proj_pts, "Why": x.driver}),
                        hide_index=True, width="stretch", column_config={
                            "Player": st.column_config.TextColumn(pinned=True),
                            **{k: st.column_config.NumberColumn(format="%.2f", width="small")
                               for k in ("PTS now", "PTS usual", "Shots now", "Shots usual", "Proj PTS")},
                            "Form": st.column_config.NumberColumn(format="%+.1f", width="small",
                                                                  help="Recent games above (+) or below (−) his usual, in "
                                                                       "standard errors: ±1 notable, ±2 rare"),
                            "Why": st.column_config.TextColumn(width="large")})
                st.markdown("#### Running hot")
                hot_, cold_ = fm[fm.heat > 0.25], fm[fm.heat < -0.25]
                table(hot_.sort_values("heat", ascending=False).head(15)) if len(hot_) else st.caption("Nobody clearly above his usual rate.")
                st.markdown("#### Running cold")
                table(cold_.sort_values("heat").head(15)) if len(cold_) else st.caption("Nobody clearly below his usual rate.")
                st.caption(f"Per game. Now = his last {TR.FORM_N} regular-season games; usual = the {TR.BASE_N} before "
                           "those. A run built on shooting % alone tends to fade; one built on more shots tends to last.")
    with tabs["Streaks"]:
        if tabs["Streaks"].open:
            sk = TR.streaks(hist, pp, season)
            if sk.empty:
                st.info("No rare active streaks this season.")
            else:
                lad = pp.set_index("player")
                for kind, title in (("Hot", "Active streaks"), ("Cold", "Droughts")):
                    x = sk[sk.kind == kind]
                    st.markdown(f"#### {title}")
                    if x.empty:
                        st.caption("None of note.")
                        continue
                    pr_ = np.array([ge(lad.at[r.player, f"{r.stat}_lad"], int(r.k)) if r.player in lad.index and
                                    lad.at[r.player, f"{r.stat}_lad"] is not None else np.nan for r in x.itertuples()], dtype=float)
                    pr_ = pr_ if kind == "Hot" else 1 - pr_
                    t = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight), "Streak": x.streak,
                                      "Games": x.games, "Since": pd.to_datetime(x.since).dt.strftime("%b %d"),
                                      "During it": x.during, "Usual": ((x.usual if kind == "Hot" else 1 - x.usual) * 100).round(0),
                                      "Odds of this run": x.odds.map(lambda v: f"1 in {1 / max(v, 1e-6):,.0f}"),
                                      "Continues tonight": pr_})
                    t, cfg = pct_cols(t, ["Continues tonight"])
                    cfg["Usual"] = st.column_config.NumberColumn(format="%.0f%%", width="small",
                                                                 help="How often he usually clears (drought: misses) the line")
                    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption(f"Active runs this season under {TR.RARE:.0%} likely at the player's usual rate (his games "
                           "before the run, shrunk toward his position). Continues tonight = the model's true chance.")
    with tabs["Hit rates"]:
        if tabs["Hit rates"].open:
            c1, c2 = st.columns([3, 1])
            stat_l = c1.segmented_control("Stat", list(HIT), default="Points", key="tr_hstat") or "Points"
            s_, dflt = HIT[stat_l]
            use_bal = c2.toggle("Balanced line", value=True, key="tr_hbal",
                                help="Each player's own balanced oX.5 line tonight; off = one line for everyone")
            line = st.number_input("Line (half-point)", 0.5, 40.5, dflt, 1.0, key=f"tr_hline_{s_}", disabled=use_bal)
            rows = []
            for r in pp.itertuples():
                lad = getattr(r, f"{s_}_lad", None)
                lad = json.loads(lad) if isinstance(lad, str) else lad
                if lad is None or (isinstance(lad, float) and np.isnan(lad)):
                    continue
                ln = C.M.balanced_line(list(lad)) if use_bal else float(np.floor(line) + 0.5)
                x = hist[hist.player == r.player]
                if s_ == "fow":
                    x = x[x.foa > 0]
                v = x[s_]
                if len(v) < 3:
                    continue
                cs = v[x.season == season]
                po = ge(lad, int(ln + 0.5))
                rows.append({"Player": r.Player, "Team": r.Team, "Tonight": tonight(r.Team), "Line": f"o{ln:g} {SHORT[s_]}",
                             "Proj": getattr(r, s_), "Model over": po, "True odds": american(po),
                             "Last 5": (v.tail(5) > ln).mean(), "Last 10": (v.tail(10) > ln).mean(),
                             "Season": (cs > ln).mean() if len(cs) else np.nan, "GP season": len(cs)})
            if not rows:
                st.info("Not enough history.")
            else:
                t = pd.DataFrame(rows).sort_values("Last 10", ascending=False)
                t, cfg = pct_cols(t, ["Model over", "Last 5", "Last 10", "Season"])
                cfg |= {"Proj": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "Player": st.column_config.TextColumn(pinned=True, width=150)}
                st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=min(700, ui.fit_height(len(t))))
                st.caption("Share of his regular-season games over the line. Model over = tonight's true chance of the "
                           "same line; a hit rate far above it is usually a small sample or an old role.")
    with tabs["Matchups"]:
        if tabs["Matchups"].open:
            mu = TR.matchups(allh, pp, opp)
            if len(mu):
                def mt(x):
                    st.dataframe(pd.DataFrame({
                        "Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight), "GP vs": x.gp_vs,
                        "PTS vs": x.pts_vs.astype(int), "PTS/G vs": x.ppg_vs, "PTS/G others": x.pts_o,
                        "Last meeting": pd.to_datetime(x["last"]).dt.strftime("%b %d, %Y"), "Proj PTS": x.pts}),
                        hide_index=True, width="stretch", column_config={
                            "Player": st.column_config.TextColumn(pinned=True),
                            **{k: st.column_config.NumberColumn(format="%.2f") for k in ("PTS/G vs", "PTS/G others", "Proj PTS")}})
                st.markdown("#### Plays well against tonight's opponent")
                mt(mu[mu.score > 0].sort_values("score", ascending=False).head(12))
                st.markdown("#### Struggles against tonight's opponent")
                mt(mu[mu.score < 0].sort_values("score").head(12))
                st.caption("Every NLL game against tonight's opponent (3+), against his rate versus everyone else, gap "
                           "shrunk toward zero for small samples. Rosters turn over: treat it as colour.")
            st.markdown("#### Head to head")
            gl = [r for r in games if {r.home, r.away} & teams]
            if gl:
                r = st.selectbox("Game", gl, format_func=lambda r: f"{r.away} @ {r.home}", key="tr_h2h")
                matchup_history(r.home, r.away)
    with tabs["Milestones"]:
        if tabs["Milestones"].open:
            ms = TR.milestones(pg[(pg.date < pd.Timestamp(day)) & pg.player.isin(pp.player)], pp)
            if ms.empty:
                st.info("No milestones within reach tonight.")
            else:
                x = ms.sort_values(["needs", "target"], ascending=[True, False])
                lad = pp.set_index("player")
                pr_ = [ge(lad.at[r.player, f"{r.stat}_lad"], int(r.needs)) if r.stat != "games" and
                       lad.at[r.player, f"{r.stat}_lad"] is not None else np.nan for r in x.itertuples()]
                lab = {"pts": "points", "g": "goals", "a": "assists", "lb": "loose balls", "cto": "caused turnovers",
                       "fow": "faceoff wins", "games": "games"}
                t = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight),
                                  "Milestone": x.target.astype(str) + " career " + x.stat.map(lab), "Now": x.now,
                                  "Needs": x.needs, "Proj tonight": x.proj, "Chance tonight": pr_})
                t, cfg = pct_cols(t, ["Chance tonight"])
                cfg["Proj tonight"] = st.column_config.NumberColumn(format="%.1f")
                st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption("NLL career totals (regular season and playoffs, 2006 on): every 100 points and assists, 50 "
                           "goals, 250 loose balls, 50 caused turnovers, 500 faceoff wins, 50 games.")
    with tabs["Team form"]:
        if tabs["Team form"].open:
            n = st.segmented_control("Games", [3, 5, 10], default=5, key="tr_tn", format_func=lambda n: f"Last {n}") or 5
            tg = TR.team_games(g, pg, day)
            tf = TR.team_form(tg[~tg.playoffs], sorted(teams), n)
            if tf.empty:
                st.info("No team games yet.")
            else:
                st.dataframe(pd.DataFrame({
                    " ": tf.team.map(C.LOGO), "Team": tf.team.map(team_name), "Tonight": tf.team.map(tonight),
                    "Record": tf.w.astype(str) + "-" + tf.l.astype(str), "Results": tf["last"], "GF/G": tf.gf, "GA/G": tf.ga,
                    "Diff/G": tf.gf - tf.ga, "Shot share": tf.shot_share * 100, "FO%": tf.fo * 100}),
                    hide_index=True, width="stretch", column_config={
                        " ": st.column_config.ImageColumn(" ", width=32),
                        **{k: st.column_config.NumberColumn(format="%.1f") for k in ("GF/G", "GA/G")},
                        "Diff/G": st.column_config.NumberColumn(format="%+.1f"),
                        **{k: st.column_config.NumberColumn(format="%.1f%%") for k in ("Shot share", "FO%")}})
                st.caption("Regular-season games, results oldest to newest. A team winning on a low shot share is the "
                           "one most likely to be over-rated by its record.")


def trends_overview(p, hist, tonight):
    c1, c2 = st.columns([1.4, 1])
    stat_l = c1.selectbox("Stat", list(HIT), key="tr_stat")
    s, dflt = HIT[stat_l]
    line = c2.number_input("Line (half-point)", 0.5, 40.5, dflt, 1.0, key=f"tr_line_{s}")
    line = float(np.floor(line) + 0.5)
    k = int(line + 0.5)
    rows = []
    for r in p.itertuples():
        x = hist[hist.player == r.player]
        if s == "fow":
            x = x[x.foa > 0]
        x = x[s]
        lad = getattr(r, f"{s}_lad", None)
        if len(x) < 3 or lad is None or (isinstance(lad, float) and np.isnan(lad)):
            continue
        cs = x[hist.loc[x.index].season == C.CURRENT_SEASON]
        hits = (x >= k).astype(int).to_numpy()
        streak = 0
        for v in hits[::-1]:
            if v == hits[-1]:
                streak += 1
            else:
                break
        rows.append({"Team": r.Team, "Pos": r.Pos, "Player": r.Player, "Tonight": tonight(r.Team), "Proj": getattr(r, s),
                     "Model over": ge(lad, k), "Last 5": x.tail(5).mean(), "Last 10": x.tail(10).mean(),
                     "Season": cs.mean() if len(cs) else np.nan, "Hit L10": (x.tail(10) >= k).mean(),
                     "Hit season": (cs >= k).mean() if len(cs) else np.nan,
                     "Streak": f"{'over' if hits[-1] else 'under'} ×{streak}"})
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("Not enough history.")
        return
    t["Form vs proj"] = t["Last 10"] - t.Proj
    t = t.sort_values("Proj", ascending=False)
    t, cfg = pct_cols(t, ["Model over", "Hit L10", "Hit season"])
    cfg |= {c: st.column_config.NumberColumn(format="%.2f", width="small") for c in ["Proj", "Last 5", "Last 10", "Season"]}
    cfg["Form vs proj"] = st.column_config.NumberColumn(format="%+.2f", width="small")
    cfg["Player"] = st.column_config.TextColumn(pinned=True, width=160)
    st.dataframe(t, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(t))), column_config=cfg)
    st.caption(f"Over = o{line:g} {stat_l.lower()}. Regular-season games. Short runs are mostly noise: the model already "
               "weights recent games.")


# ================================================================ SEASON
@st.cache_data(max_entries=8, show_spinner="Simulating the rest of the season (10,000 runs)…")
def _season(date: str, ovk: str, v: str):
    c, lock = C._ctx(date, v)
    with lock:
        ov = json.loads(ovk)
        sim = C.PJ.season_sim(c, ov)
        ps, gs = C.PJ.player_season(c, sim, ov)
    sim = {k: v_ for k, v_ in sim.items() if k not in ("sides",)}
    sim["XG"] = sim["XG"].tolist()
    return sim, ps, gs


def season_asof() -> str:
    """Sidebar 'Projected as of' (today, or the morning of a past game date this season = backtest view)."""
    today = str(dt.date.today())
    s = C.schedule()
    s = s[(s.season == C.CURRENT_SEASON) & s.final & (s.date < pd.Timestamp(today))]
    past = sorted({str(d)[:10] for d in s.date}, reverse=True)
    opts = [today] + past
    if st.session_state.get("se_asof") not in opts:
        st.session_state["se_asof"] = today
    return st.sidebar.selectbox("Projected as of", opts, key="se_asof",
                                format_func=lambda d: "Today" if d == today else f"{pd.Timestamp(d):%b %d, %Y} (backtest)",
                                help="Pick a past date to see what the model projected that morning, using only "
                                     "games before it.")


def season_ov_on() -> bool:
    if not C.n_overrides():
        return True
    return st.sidebar.toggle("Apply season overrides", value=True, key="se_use_ov",
                             help="Turn off to see the model alone, without your saved changes")


def season(asof: str | None = None, use_ov: bool | None = None):
    asof = asof or st.session_state.get("se_asof") or str(dt.date.today())
    use_ov = st.session_state.get("se_use_ov", True) if use_ov is None else use_ov
    ovk = C.ov_key() if use_ov else "{}"
    sim, ps, gs = _season(str(asof)[:10], ovk, C.ver())
    sim["XG"] = np.array(sim["XG"])
    return sim, ps, gs


def season_sidebar(odds=True, page=""):
    if odds:
        C.odds_toggle()
    asof = season_asof()
    on = season_ov_on() if page != "teams" else True
    if page == "teams":
        st.session_state["se_use_ov"] = True
    C.sidebar_status()
    return asof, on


def season_header(title: str, sub: str):
    sv = C.overrides().get("season", {})
    n = sum(len(sv.get(k) or {}) for k in ("team", "moves", "games", "activate", "depth", "starts", "pos"))
    on = st.session_state.get("se_use_ov", True)
    asof = st.session_state.get("se_asof") or str(dt.date.today())
    meta = fresh() + (ui.pill(f"{n} season override{'s' * (n != 1)}" + ("" if on else " · off"), "amber" if on else "grey")
                      if n else "")
    if asof != str(dt.date.today()):
        meta += ui.pill(f"As of {pd.Timestamp(asof):%b %d}", "grey")
    ui.header(title, kicker=f"Season {C.CURRENT_SEASON - 1}-{str(C.CURRENT_SEASON)[2:]}", sub=sub, meta=meta)


def season_metrics(T: pd.DataFrame):
    s = C.schedule()
    s = s[(s.season == C.CURRENT_SEASON) & (s.phase == "REG")]
    a, b, c, d = st.columns(4)
    a.metric("Games played", f"{int(s.final.sum())} of {len(s)}")
    b.metric("Favourite", f"{T.sort_values('champion').team.iloc[-1]} {T.champion.max():.0%}", help="Title odds")
    top = T.sort_values("proj_w").iloc[-1]
    c.metric("Most projected wins", f"{top.team} {top.proj_w:.1f}")
    g = C.tables()["games"]
    cur = g[(g.season == C.CURRENT_SEASON) & ~g.playoffs]
    d.metric("Goals per game", f"{(cur.hg + cur.ag).mean():.1f}" if len(cur) else "—",
             delta=f"{(cur.hg + cur.ag).mean() - (g[(g.season == C.CURRENT_SEASON - 1) & ~g.playoffs].pipe(lambda x: x.hg + x.ag).mean()):+.1f} vs last season" if len(cur) else None,
             delta_color="off")


def page_standings():
    season_sidebar(page="standings")
    season_header("Standings", "Current record plus 10,000 simulations of the remaining schedule with current lineups. "
                               "Top 8 make the playoffs.")
    sim, _, _ = season()
    T = sim["table"]
    season_metrics(T)
    import altair as alt
    tab = pd.DataFrame({"Team": T.team.map(team_name), "W-L": T.w.astype(str) + "-" + T.l.astype(str),
                        "Proj W": T.proj_w, "Proj L": T.proj_l,
                        "Wins 80%": T.w_p10.round().astype(int).astype(str) + "–" + T.w_p90.round().astype(int).astype(str),
                        "Proj GD": T.proj_gd.round(0), "Rating": T.rating, "xGF/G": T.xg_for, "xGA/G": T.xg_against,
                        "Playoffs": T.playoffs, "Top 4": T.top4, "1st": T["first"], "Champion": T.champion})
    tab, cfg = pct_cols(tab, ["Playoffs", "Top 4", "1st", "Champion"])
    cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Proj L": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Proj GD": st.column_config.NumberColumn(format="%+.0f", width="small"),
            "Rating": st.column_config.NumberColumn(format="%+.2f", width="small",
                                                    help="Score-rating margin per game vs an average team, neutral site (incl. season overrides)"),
            "xGF/G": st.column_config.NumberColumn(format="%.1f", width="small", help="Expected goals for per game vs the league (current lineup)"),
            "xGA/G": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Team": st.column_config.TextColumn(pinned=True, width=170)}
    st.dataframe(tab, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(tab)))
    st.caption("Ranked by projected wins, then goal difference (the simulation's tiebreak; the NLL uses head-to-head first). "
               "80% range = wins in 8 of 10 simulated seasons. Each simulated season draws a team-strength shock, because "
               "strength forecasts are only loosely right; that keeps the odds honest.")
    left, right = ui.flow(2, 420, gap="large", key="stcharts")
    order = T.team.map(team_name).tolist()
    with left:
        wd = sim["wins_dist"].reset_index(names="Wins").melt("Wins", var_name="team", value_name="p")
        wd["Team"] = wd.team.map(team_name)
        st.markdown("##### Final win totals")
        st.altair_chart(alt.Chart(wd[wd.p > 0.002]).mark_rect().encode(
            x=alt.X("Wins:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("Team:N", sort=order, title=None),
            color=alt.Color("p:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["Team", "Wins", alt.Tooltip("p:Q", format=".1%")]).properties(height=32 * len(order)), width="stretch")
    with right:
        sd = sim["seeds"].copy()
        sd.index = sd.index.map(team_name)
        long = sd.reset_index(names="Team").melt("Team", var_name="Seed", value_name="p")
        st.markdown("##### Final league position")
        st.altair_chart(alt.Chart(long[long.p > 0.002]).mark_rect().encode(
            x=alt.X("Seed:O", title="Finish (1 = best record)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Team:N", sort=order, title=None), color=alt.Color("p:Q", scale=alt.Scale(scheme="oranges"), legend=None),
            tooltip=["Team", "Seed", alt.Tooltip("p:Q", format=".1%")]).properties(height=32 * len(order)), width="stretch")
    st.markdown("##### Remaining schedule")
    sch = sim["schedule"].copy()
    team = st.selectbox("Team", ["All teams"] + sorted(T.team), format_func=lambda t: t if t == "All teams" else team_name(t), key="st_team")
    if team != "All teams":
        sch = sch[(sch.home == team) | (sch.away == team)]
    sch = sch.sort_values("date")
    out = pd.DataFrame({"Date": pd.to_datetime(sch.date).dt.strftime("%a %b %d"), "Week": sch.week, "Game": sch.away + " @ " + sch.home,
                        "Proj": sch.xg_away.round(1).astype(str) + " – " + sch.xg_home.round(1).astype(str),
                        "Home win": sch.p_home, "Away win": 1 - sch.p_home})
    out, cfg = pct_cols(out, ["Home win", "Away win"])
    st.dataframe(out, hide_index=True, width="stretch", height=min(600, ui.fit_height(len(out))), column_config=cfg)


def page_playoffs():
    season_sidebar(page="playoffs")
    season_header("Playoffs", "Top 8 make it. Quarterfinals: one game at the higher seed (1v8, 2v7, 3v6, 4v5). "
                              "Semifinals (re-seeded) and the Final: best of three, higher seed hosts games 1 and 3.")
    sim, _, _ = season()
    T = sim["table"].sort_values("champion", ascending=False)
    season_metrics(T)
    t = pd.DataFrame({"Team": T.team.map(team_name), "Proj W": T.proj_w, "Avg seed": T.avg_seed, "Make playoffs": T.playoffs,
                      "Top 4 seed": T.top4, "Semifinal": T.semi, "Final": T.final, "Champion": T.champion,
                      "Title odds": T.champion.map(american)})
    t, cfg = pct_cols(t, ["Make playoffs", "Top 4 seed", "Semifinal", "Final", "Champion"])
    cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f"), "Avg seed": st.column_config.NumberColumn(format="%.1f"),
            "Team": st.column_config.TextColumn(pinned=True, width=170),
            "Title odds": st.column_config.TextColumn(help="True odds (no margin) to win the Final")}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(t)))
    import altair as alt
    d = T.melt(id_vars="team", value_vars=["playoffs", "semi", "final", "champion"], var_name="Round", value_name="p")
    d["Round"] = d.Round.map({"playoffs": "1 Playoffs", "semi": "2 Semifinal", "final": "3 Final", "champion": "4 Champion"})
    d["Team"] = d.team.map(team_name)
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        y=alt.Y("Team:N", sort=T.team.map(team_name).tolist(), title=None), x=alt.X("p:Q", title="Probability", axis=alt.Axis(format="%")),
        color=alt.Color("Round:N", scale=alt.Scale(scheme="blues"), legend=alt.Legend(orient="top", title=None)),
        xOffset="Round:N", tooltip=["Team", "Round", alt.Tooltip("p:Q", format=".1%")]).properties(height=46 * len(T)), width="stretch")
    st.caption("Playoff games use the same game model (home floor, current lineups and goalies) with each simulated season's "
               "team-strength shock. Bracket format as in 2024-2026.")
    playoff_bracket(sim)
    playoff_matrix(sim)


def _p_one_game(XG, teams, h, a, neutral=False) -> float:
    from scipy.stats import skellam
    i, j = teams.index(h), teams.index(a)
    p1 = float(1 - skellam.cdf(0, *XG[i, j]) + skellam.pmf(0, *XG[i, j]) * 0.51)
    if not neutral:
        return p1
    p2 = float(skellam.cdf(-1, *XG[j, i]) + skellam.pmf(0, *XG[j, i]) * 0.49)
    return (p1 + p2) / 2


def playoff_bracket(sim):
    """Most likely seeding (each seed filled by the team most often in it) and the quarterfinal pairings."""
    sd = sim["seeds"]
    taken, seed_team = set(), {}
    for k in range(1, min(8, sd.shape[1]) + 1):
        col = sd[k].drop(index=list(taken), errors="ignore")
        if col.empty:
            break
        t = col.idxmax()
        seed_team[k] = (t, float(col.max()))
        taken.add(t)
    if len(seed_team) < 8:
        return
    T = sim["table"].set_index("team")
    st.markdown("##### Most likely bracket")
    cards = []
    for hi, lo in ((1, 8), (4, 5), (2, 7), (3, 6)):
        (th, ph), (tl, pl) = seed_team[hi], seed_team[lo]
        pw = _p_one_game(sim["XG"], sim["teams"], th, tl)
        cards.append(f"""<div class="card"><div class="t"><span>Quarterfinal · {hi} v {lo}</span>
            <span class="pill grey">one game at {esc(th)}</span></div>
            <table><tr><td class="m">{hi}</td><td>{C.logo(th, 18)} <b>{esc(team_name(th))}</b></td>
            <td class="r">{pw:.0%} · {american(pw)}</td></tr>
            <tr><td class="m">{lo}</td><td>{C.logo(tl, 18)} {esc(team_name(tl))}</td>
            <td class="r">{1 - pw:.0%} · {american(1 - pw)}</td></tr></table>
            <div class="s">Chance of this seed {ph:.0%} / {pl:.0%} · title {T.champion[th]:.0%} / {T.champion[tl]:.0%}</div></div>""")
    st.html(ui.CSS + '<div class="cards">' + "".join(cards) + "</div>")
    st.caption("Each seed filled by the team that most often finishes there in the simulations. Win chances: one game "
               "at the higher seed, current lineups, true odds. Semifinals re-seed (top remaining seed meets the lowest).")


def playoff_matrix(sim):
    st.markdown("##### Head to head in a playoff game")
    T = sim["table"].sort_values("champion", ascending=False)
    order = list(T.team)
    venue = st.segmented_control("Venue", ["Row team at home", "Neutral"], default="Row team at home", key="po_venue") \
        or "Row team at home"
    mat = pd.DataFrame([[_p_one_game(sim["XG"], sim["teams"], a, b, venue == "Neutral") if a != b else np.nan
                         for b in order] for a in order], index=[team_name(x) for x in order], columns=order)
    if odds_mode():
        st.dataframe(mat.map(lambda v: american(v) if pd.notna(v) else "—"), width="stretch")
    else:
        st.dataframe((mat * 100).round(0), width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="%d%%", width="small") for c in order})
    st.caption("Row team's true chance of beating the column team in one game (overtime included), current lineups and "
               "goalies. Neutral = average of the two home floors.")


def page_season_players():
    season_sidebar(odds=False, page="season")
    season_header("Player totals", "Regular-season totals: actual so far + projected rest of season (ratings × remaining "
                                   "games × chance of dressing). Team scoring is scaled to each team's projected goals.")
    sim, ps, gs = season()
    view = st.segmented_control("View", ["Season totals", "League leaders", "Goalies"], default="Season totals", key="sp_view") or "Season totals"
    if view == "Goalies":
        g = gs.sort_values("proj_sv", ascending=False)
        st.dataframe(pd.DataFrame({"Goalie": g.Player, "Team": g.Team, "GP": g.gp.astype(int), "W": g.w.astype(int), "SV": g.sv.astype(int),
                                   "GA": g.ga.astype(int), "Starts left": g.games_left.round(0), "Save % rating": g.sv_rate,
                                   "Proj SV": g.proj_sv.round(0), "Proj GA": g.proj_ga.round(0)}), hide_index=True, width="stretch",
                     column_config={"Save % rating": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Projected starter takes every remaining start (change on Season › Teams or Lineups).")
        return
    c1, c2, c3 = st.columns([2, 1.4, 1.2])
    teams = c1.multiselect("Teams", sorted(ps.Team.unique()), placeholder="All teams", key="sp_teams", format_func=team_name)
    pos = c2.multiselect("Position", ["F", "T", "D"], placeholder="All", key="sp_pos")
    search = c3.text_input("Find player", placeholder="Name", key="sp_find")
    x = ps.copy()
    if teams:
        x = x[x.Team.isin(teams)]
    if pos:
        x = x[x.Pos.isin(pos)]
    if search:
        x = x[x.Player.str.contains(search, case=False, na=False)]
    if view == "League leaders":
        cols = ui.flow(3, 300, key="sleaders")
        for col, (s, lab) in zip(cols * 2, [("proj_pts", "Points"), ("proj_g", "Goals"), ("proj_a", "Assists"),
                                            ("proj_sog", "Shots on goal"), ("proj_lb", "Loose balls"), ("proj_cto", "Caused turnovers")]):
            with col:
                st.markdown(f"##### {lab}")
                y = x.nlargest(10, s)
                st.dataframe(pd.DataFrame({"Player": y.Player, "Team": y.Team, "Now": y[s.replace("proj_", "")].astype(int),
                                           "Proj": y[s].round(0).astype(int)}), hide_index=True, width="stretch")
        return
    x = x.sort_values("proj_pts", ascending=False)
    out = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Pos": x.Pos, "GP": x.gp.astype(int), "G": x.g.astype(int), "A": x.a.astype(int),
                        "PTS": x.pts.astype(int), "Games left": x.games_left.round(1), "Proj GP": x.proj_gp.round(1),
                        "Proj G": x.proj_g.round(1), "Proj A": x.proj_a.round(1), "Proj PTS": x.proj_pts.round(1),
                        "Proj SOG": x.proj_sog.round(0), "Proj LB": x.proj_lb.round(0), "Proj CTO": x.proj_cto.round(0)})
    st.dataframe(out, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(out))),
                 column_config={"Player": st.column_config.TextColumn(pinned=True, width=170)})
    st.download_button("Download (CSV)", out.to_csv(index=False), "nll_player_season.csv", "text/csv")


# ---------------------------------------------------------------- Teams (season-long overrides + team hub)
@st.cache_data(show_spinner=False)
def team_stats(season: int, v: str, playoffs: bool = False) -> pd.DataFrame:
    T = C._tables(v)
    g = T["games"]
    g = g[(g.season == season) & (g.playoffs == playoffs)]
    pg = T["player_games"]
    pg = pg[pg.game_id.isin(g.game_id)]
    gl = C._lake("goals", v)
    gl = gl[gl.game_id.isin(g.game_id)]
    pn = C._lake("penalties", v)
    pn = pn[pn.game_id.isin(g.game_id)]
    rows = []
    for t in sorted(set(g.home) | set(g.away)):
        h, a = g[g.home == t], g[g.away == t]
        gp = len(h) + len(a)
        w = int((h.hg > h.ag).sum() + (a.ag > a.hg).sum())
        otl = int(((h.hg < h.ag) & h.ot).sum() + ((a.ag < a.hg) & a.ot).sum())
        gf = h.hg.sum() + a.ag.sum()
        ga = h.ag.sum() + a.hg.sum()
        mine = pg[pg.team == t]
        opp = pg[pg.game_id.isin(pd.concat([h.game_id, a.game_id])) & (pg.team != t)]
        ppg = gl[(gl.team == t) & gl.pp.fillna(False)].shape[0]
        ppga = gl[(gl.team != t) & gl.game_id.isin(pd.concat([h.game_id, a.game_id])) & gl.pp.fillna(False)].shape[0]
        pim = pn[pn.team == t].minutes.sum()
        rows.append(dict(team=t, GP=gp, W=w, L=gp - w, OTL=otl, GF=gf, GA=ga, GD=gf - ga, GF_G=gf / gp, GA_G=ga / gp,
                         SOG_G=mine.sog.sum() / gp, SA_G=opp.sog.sum() / gp, Sh=100 * gf / max(mine.sog.sum(), 1),
                         SvPct=1 - ga / max(opp.sog.sum(), 1), LB_G=mine.lb.sum() / gp, TO_G=mine.to.sum() / gp,
                         CTO_G=mine.cto.sum() / gp, PIM_G=pim / gp, PPG=ppg, PPGA=ppga,
                         FO=100 * mine.fow.sum() / max(mine.foa.sum(), 1) if mine.foa.sum() > 0 else np.nan,
                         Home=f"{int((h.hg > h.ag).sum())}-{int((h.hg < h.ag).sum())}",
                         Away=f"{int((a.ag > a.hg).sum())}-{int((a.ag < a.hg).sum())}"))
    return pd.DataFrame(rows).sort_values(["W", "GD"], ascending=False)


SOV_HELP = """
**Season changes** feed Standings, Playoffs and Player totals (and every game on the Today pages):
- **Team strength**: goals scored and allowed per game against an average team (neutral floor), next to the
  model's value. Use it for what the ratings can't see yet.
- **Depth chart** and **Goalies** (tabs): who dresses and where for the rest of the season, and how the remaining
  starts split between goalies.
- **Roster moves**: put a player on another team (trade, signing). His ratings come with him; the new team's
  projected lineup picks him up if he's among its best at his position.
- **Games missed**: remaining games a player will sit (injury, suspension). Season totals drop accordingly.
Single-game changes (scratches, a goalie start) go on **Lineups**.
"""


def page_teams():
    season_sidebar(page="teams")
    season_header("Teams", "Team hub: projected lineup and depth, schedule, stats and season-long overrides")
    sim, ps, gs = season()
    T = sim["table"].set_index("team")
    teams = sorted(T.index)
    team = st.selectbox("Team", teams, format_func=team_name, key="tm_team")
    c = C.ctx(str(dt.date.today()))
    ov = json.loads(json.dumps(C.overrides()))
    sov = ov.setdefault("season", {})
    r = T.loc[team]
    st.html(ui.CSS + TEAM_CSS + f"""<div class="tbanner" style="border-left:6px solid {COLOR.get(team, '#888')}">
      {C.logo(team, 64)}<div><div class="tbn">{esc(team_name(team))}</div>
      <div class="tbs">League rank by projected wins: {int((T.proj_w > r.proj_w).sum()) + 1} of {len(T)}</div></div></div>
      <div class="sov-row">
      <div class="sov-k" style="border-top:4px solid {COLOR.get(team, '#888')}"><div class="l">Record</div><div class="v">{int(r.w)}-{int(r.l)}</div>
        <div class="d">projected {r.proj_w:.1f}-{r.proj_l:.1f} · {r.w_p10:.0f}–{r.w_p90:.0f} wins in 8 of 10</div></div>
      <div class="sov-k"><div class="l">Team rating</div><div class="v {'up' if r.rating > 0 else 'dn'}">{r.rating:+.2f}</div>
        <div class="d">goals per game vs average · xGF {r.xg_for:.1f} · xGA {r.xg_against:.1f}</div></div>
      <div class="sov-k"><div class="l">Playoffs · title</div><div class="v">{r.playoffs:.0%} · {r.champion:.0%}</div>
        <div class="d">avg seed {r.avg_seed:.1f} · title true odds {american(r.champion)}</div></div>
      <div class="sov-k"><div class="l">Goalie</div><div class="v" style="font-size:1.05rem">{esc(sim_goalie(team))}</div>
        <div class="d">projected starter</div></div></div>""")
    st.html(court_html(team, c, ov, sov, ps, gs))
    n_all = len(season_changes(ov, c))
    tabs = st.tabs(["Depth chart", "Goalies", "Roster & ratings", "Schedule & results", "Team stats", "Season overrides",
                    f"All changes ({n_all})", "League overview"])
    with tabs[0]:
        depth_editor(team, c, ov, sov, ps)
    with tabs[1]:
        goalie_split_editor(team, c, ov, sov, gs)
    with tabs[6]:
        all_changes(c, ov)
    tabs = [tabs[0], tabs[2], tabs[3], tabs[4], tabs[5], tabs[7]]
    with tabs[1]:
        ro = c._roster(ov)
        ro = ro[ro.team == team]
        ids = [int(p) for p in ro.player.dropna()]
        rk = c.runner_table([p for p in ids if c.pos.get(p) != "G"])
        cur = C.tables()["player_games"]
        cur = cur[(cur.season == C.CURRENT_SEASON) & (cur.team == team)].groupby("player").agg(GP=("game_id", "nunique"), G=("g", "sum"),
                                                                                             A=("a", "sum"), PTS=("pts", "sum"))
        st.dataframe(pd.DataFrame({"#": [ro.set_index("player").num.get(p, "") for p in rk.index], "Player": rk["name"], "Pos": rk.pos,
                                   "GP": [cur.GP.get(p, 0) for p in rk.index], "G": [cur.G.get(p, 0) for p in rk.index],
                                   "A": [cur.A.get(p, 0) for p in rk.index], "PTS": [cur.PTS.get(p, 0) for p in rk.index],
                                   "Model pts/G": rk.pts.round(2), "Shots/G": rk.sog.round(2), "Sh%": (100 * rk.shp).round(1),
                                   "LB/G": rk.lb.round(2), "CTO/G": rk.cto.round(2), "GP (4 yrs)": rk.gp.fillna(0).astype(int)})
                     .sort_values("Model pts/G", ascending=False), hide_index=True, width="stretch", height=min(760, ui.fit_height(len(rk))))
        gk = [p for p in ids if c.pos.get(p) == "G"]
        if gk:
            st.markdown("##### Goalies")
            st.dataframe(pd.DataFrame({"Goalie": [c.names.get(g) for g in gk], "Save % rating": [c.GR.sv.get(g, np.nan) for g in gk],
                                       "GP (4 yrs)": [int(c.GR.gp.get(g, 0) or 0) for g in gk]}), hide_index=True,
                         column_config={"Save % rating": st.column_config.NumberColumn(format="%.3f")})
    with tabs[2]:
        s = C.schedule()
        s = s[(s.season == C.CURRENT_SEASON) & ((s.home == team) | (s.away == team))].copy()
        ph = sim["schedule"].set_index("nll_id").p_home
        s["Opp"] = np.where(s.home == team, s.away, s.home)
        s["H/A"] = np.where(s.home == team, "vs", "@")
        s["Result"] = [("W " if (hg > ag) == (h == team) else "L ") + (f"{int(hg)}-{int(ag)}" if h == team else f"{int(ag)}-{int(hg)}")
                       if f else "" for f, hg, ag, h in zip(s.final, s.hg, s.ag, s.home)]
        s["Win prob"] = [(ph.get(i) if h == team else 1 - ph.get(i)) if i in ph.index else np.nan for i, h in zip(s.nll_id, s.home)]
        out = pd.DataFrame({"Date": s.date.dt.strftime("%a %b %d"), "Week": s.week, "": s["H/A"], "Opponent": s.Opp.map(team_name),
                            "Result": s.Result, "Win prob": s["Win prob"]})
        out, cfg = pct_cols(out, ["Win prob"])
        st.dataframe(out, hide_index=True, width="stretch", height=ui.fit_height(len(out)), column_config=cfg)
    with tabs[3]:
        yrs = sorted(C.tables()["games"].season.unique(), reverse=True)
        yr = st.selectbox("Season", yrs, format_func=lambda s: f"{s - 1}-{str(s)[2:]}", key="tm_stats_yr")
        ts = team_stats(int(yr), C.ver())
        me = ts[ts.team == team]
        if me.empty:
            st.info("No games that season.")
        else:
            m = me.iloc[0]
            lg = ts.mean(numeric_only=True)
            rk_ = lambda col, asc=False: int(ts[col].rank(ascending=asc, method="min")[me.index[0]])
            k = st.columns(6)
            for i, (lab, col, fmt, asc) in enumerate([("Goals/G", "GF_G", "{:.2f}", False), ("Allowed/G", "GA_G", "{:.2f}", True),
                                                      ("Shots/G", "SOG_G", "{:.1f}", False), ("Shots allowed/G", "SA_G", "{:.1f}", True),
                                                      ("Shooting %", "Sh", "{:.1f}", False), ("Save %", "SvPct", "{:.3f}", False)]):
                k[i].metric(lab, fmt.format(m[col]), delta=f"#{rk_(col, asc)} · lg {fmt.format(lg[col])}", delta_color="off")
            k = st.columns(6)
            for i, (lab, col, fmt, asc) in enumerate([("Loose balls/G", "LB_G", "{:.1f}", False), ("Turnovers/G", "TO_G", "{:.1f}", True),
                                                      ("Caused TO/G", "CTO_G", "{:.1f}", False), ("PIM/G", "PIM_G", "{:.1f}", True),
                                                      ("PP goals", "PPG", "{:.0f}", False), ("PP goals against", "PPGA", "{:.0f}", True)]):
                k[i].metric(lab, fmt.format(m[col]), delta=f"#{rk_(col, asc)} · lg {fmt.format(lg[col])}", delta_color="off")
            pg = C.tables()["player_games"]
            g = C.tables()["games"]
            x = pg[(pg.team == team) & pg.game_id.isin(g[(g.season == yr) & ~g.playoffs].game_id)]
            nm = C.tables()["players"].set_index("player").name
            top = x.groupby("player").agg(GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"), PTS=("pts", "sum"), SOG=("sog", "sum"),
                                          LB=("lb", "sum"), CTO=("cto", "sum"), PIM=("pim", "sum")).sort_values("PTS", ascending=False)
            top.insert(0, "Player", top.index.map(nm))
            st.markdown("##### Player stats")
            st.dataframe(top, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(top))))
    with tabs[4]:
        season_overrides(team, c, ov, sov)
    with tabs[5]:
        league_overview(sim)


def depth_editor(team, c, ov, sov, ps):
    """Season depth chart: who dresses and where for the rest of the season (season override `depth` / `pos`)."""
    lu = c.lineup(team, ov)
    ro = c._roster(ov)
    ro = ro[ro.team == team]
    ids = list(dict.fromkeys(list(lu["runners"]) + [int(p) for p in ro[ro.pos != "G"].player.dropna()]))
    spos = sov.get("pos") or {}
    rr = C.PJ.apply_player_overrides(c.runner_table(ids, spos), ov.get("players", {}))
    nat = c.runner_table(ids).pos.to_dict()
    sp = ps[ps.Team == team].set_index("player")
    inj = _inj_map(str(dt.date.today()), team)
    custom = team in (sov.get("depth") or {})
    run = rr.loc[[p for p in lu["runners"] if p in rr.index]]
    cnt = run.pos.value_counts()
    tiles = [("Depth chart", "Yours" if custom else "Model's", "season override" if custom else "last game + injury report",
              "edit" if custom else ""),
             ("Dressed", f"{len(run)} runners", f"{cnt.get('F', 0)} F · {cnt.get('T', 0)} T · {cnt.get('D', 0)} D",
              "warn" if not 15 <= len(run) <= 18 else ""),
             ("Goalie", c.names.get(lu["goalie"], "?"), f"save % rating {c.goalie_sv(lu['goalie'], ov):.3f}", ""),
             ("Projected pts", f"{run.pts.sum():.1f}", "dressed runners' points per game rating", "")]
    cols = []
    for pos, lab in (("F", "Forwards"), ("T", "Transition"), ("D", "Defence")):
        q = run[run.pos == pos].sort_values("pts", ascending=False)
        rows = "".join(_lu_row(r_["name"], f"{r_.pts:.1f} pts · {sp.proj_pts.get(p, np.nan):.0f} season",
                               ([("inj", inj[p])] if p in inj else []) + ([("ov", f"{nat.get(p)}→{r_.pos}")] if r_.pos != nat.get(p) else []))
                       for p, r_ in q.iterrows()) or '<div class="empty">None</div>'
        cols.append(f'<div class="lu-col"><h5><span>{lab}</span><span>{len(q)}</span></h5>{rows}</div>')
    st.html(ui.CSS + LU_CSS + '<div class="lu-sum">' + "".join(
        f'<div class="k {k}"><div class="l">{esc(a)}</div><div class="v">{esc(b)}</div><div class="s">{esc(s_)}</div></div>'
        for a, b, s_, k in tiles) + '</div><div class="lu-depth">' + "".join(cols) + "</div>")
    t = pd.DataFrame({"Dress": [p in lu["runners"] for p in ids], "Player": rr["name"].to_numpy(),
                      "Plays as": [rr.pos[p] for p in ids], "Usual": [nat.get(p, "T") for p in ids],
                      "Status": [inj.get(p, "") for p in ids], "Pts/G": rr.pts.round(2).to_numpy(),
                      "Season pts": [sp.proj_pts.get(p, np.nan) for p in ids]}, index=ids)
    t = t.sort_values(["Dress", "Plays as", "Pts/G"], ascending=[False, True, False],
                      key=lambda x: x.map(C.POS_ORDER) if x.name == "Plays as" else x)
    with st.form(f"depth_{team}", border=False):
        ed = st.data_editor(t, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(t))),
                            disabled=["Player", "Usual", "Status", "Pts/G", "Season pts"], key=f"depth_ed_{team}",
                            column_config={"Dress": st.column_config.CheckboxColumn(width=60, pinned=True,
                                                                                   help="Dresses for the rest of the season"),
                                           "Player": st.column_config.TextColumn(width=160, pinned=True),
                                           "Plays as": st.column_config.SelectboxColumn(options=["F", "T", "D"], required=True,
                                                                                        width=80, help=C.POS_HELP),
                                           "Usual": st.column_config.TextColumn(width=55),
                                           "Season pts": st.column_config.NumberColumn(format="%.0f", help="Projected season points")})
        b1, b2 = st.columns([3, 1])
        go = b1.form_submit_button("Save depth chart", type="primary", icon=":material/save:", width="stretch")
        rs = b2.form_submit_button("Back to the model's", icon=":material/restart_alt:", width="stretch")
    st.caption(f"Dressed runners: **{int(ed.Dress.sum())}** (typical 16-17). The depth chart replaces the projected "
               "lineup in every remaining game (Standings, Playoffs, Player totals and each game); single-game changes on "
               "Lineups still apply on top. Moving a player changes his position, not his own rates.")
    if go:
        ed.index = t.index
        sov.setdefault("depth", {})[team] = [int(p) for p in ed.index[ed.Dress]]
        pv = sov.setdefault("pos", {})
        for p in ed.index:
            if ed.loc[p, "Plays as"] != nat.get(p):
                pv[str(int(p))] = ed.loc[p, "Plays as"]
            else:
                pv.pop(str(int(p)), None)
        C.save_overrides(ov, f"{team} depth chart saved")
        st.rerun()
    if rs:
        (sov.get("depth") or {}).pop(team, None)
        for p in ids:
            (sov.get("pos") or {}).pop(str(int(p)), None)
        C.save_overrides(ov, f"{team} depth chart back to the model's")
        st.rerun()


def goalie_split_editor(team, c, ov, sov, gs):
    ro = c._roster(ov)
    ro = ro[ro.team == team]
    lu = c.lineup(team, ov)
    gks = list(dict.fromkeys(([lu["goalie"]] if lu.get("goalie") else []) + [int(x) for x in ro[ro.pos == "G"].player.dropna()]))
    if not gks:
        st.info("No goalies on the roster.")
        return
    cur = {int(k): float(v) for k, v in ((sov.get("starts") or {}).get(team) or {}).items()}
    tot = sum(cur.values())
    share = {g: (cur.get(g, 0) / tot if tot else (1.0 if g == lu["goalie"] else 0.0)) for g in gks}
    left = int(gs[gs.Team == team].games_left.sum().round()) if len(gs) else 0
    t = pd.DataFrame({"Goalie": [c.names.get(g, "?") for g in gks],
                      "Save % rating": [c.goalie_sv(g, ov) for g in gks],
                      "GP (4 yrs)": [int(c.GR.gp.get(g, 0) or 0) for g in gks],
                      "Share of starts %": [round(100 * share[g]) for g in gks]}, index=gks)
    with st.form(f"gsplit_{team}", border=False):
        ed = st.data_editor(t, hide_index=True, width="stretch", disabled=["Goalie", "Save % rating", "GP (4 yrs)"],
                            key=f"gsplit_ed_{team}",
                            column_config={"Save % rating": st.column_config.NumberColumn(format="%.3f"),
                                           "Share of starts %": st.column_config.NumberColumn(min_value=0, max_value=100, step=5,
                                                                                             format="%d%%")})
        b1, b2 = st.columns([3, 1])
        go = b1.form_submit_button("Save goalie split", type="primary", icon=":material/save:", width="stretch")
        rs = b2.form_submit_button("Back to the model's", icon=":material/restart_alt:", width="stretch")
    st.caption(f"How the {left} remaining starts split (the shares are rescaled to 100%). The season simulation "
               "mixes each game's expected goals over the split; Player totals give each goalie his share. Default: "
               "the projected starter takes every start. Tonight's starter is set on Lineups.")
    if go:
        ed.index = t.index
        v = {str(int(g)): float(ed.loc[g, "Share of starts %"]) for g in ed.index if float(ed.loc[g, "Share of starts %"]) > 0}
        if v:
            sov.setdefault("starts", {})[team] = v
        C.save_overrides(ov, f"{team} goalie split saved")
        st.rerun()
    if rs:
        (sov.get("starts") or {}).pop(team, None)
        C.save_overrides(ov, f"{team} goalie split back to the model's")
        st.rerun()


def season_changes(ov: dict, c) -> list[tuple[str, str, callable]]:
    sv = ov.get("season") or {}
    nm = lambda p: c.names.get(int(p), str(p))  # noqa: E731
    out = []
    for t, d in (sv.get("team") or {}).items():
        if d.get("att") or d.get("def"):
            def f(o, t=t):
                o["season"]["team"].pop(t, None)
            out.append(("Team strength", f"{t}: goals scored {float(d.get('att', 0) or 0):+.2f}, allowed "
                                         f"{float(d.get('def', 0) or 0):+.2f} vs the model", f))
    for t, ids in (sv.get("depth") or {}).items():
        def f(o, t=t):
            o["season"]["depth"].pop(t, None)
        out.append(("Depth chart", f"{t}: {len(ids)} runners", f))
    for p, v in (sv.get("pos") or {}).items():
        def f(o, p=p):
            o["season"]["pos"].pop(p, None)
        out.append(("Position", f"{nm(p)} plays {C.LONG_POS.get(v, v).lower()}", f))
    for t, d in (sv.get("starts") or {}).items():
        tot = sum(float(x) for x in d.values()) or 1
        def f(o, t=t):
            o["season"]["starts"].pop(t, None)
        out.append(("Goalie split", f"{t}: " + ", ".join(f"{nm(g)} {float(x) / tot:.0%}" for g, x in d.items()), f))
    for p, t in (sv.get("moves") or {}).items():
        def f(o, p=p):
            o["season"]["moves"].pop(p, None)
        out.append(("Roster move", f"{nm(p)} → {t}", f))
    for p, t in (sv.get("activate") or {}).items():
        def f(o, p=p):
            o["season"]["activate"].pop(p, None)
        out.append(("Activated", f"{nm(p)} ({t})", f))
    for p, n in (sv.get("games") or {}).items():
        def f(o, p=p):
            o["season"]["games"].pop(p, None)
        out.append(("Games missed", f"{nm(p)}: {float(n):g}", f))
    return out


def all_changes(c, ov):
    ch = season_changes(ov, c)
    if not ch:
        st.caption("No season changes: every season page shows the model alone.")
        return
    for i, (kind, txt, undo) in enumerate(ch):
        a, b = st.columns([5, 1])
        a.markdown(ui.pill(kind, "amber") + esc(txt), unsafe_allow_html=True)
        if b.button("Undo", key=f"sov_undo_{i}"):
            undo(ov)
            C.save_overrides(ov, f"Undid: {txt}")
            st.rerun()
    if st.button("Clear all season changes", icon=":material/delete_sweep:", key="sov_clear_all"):
        ov["season"] = {}
        C.save_overrides(ov, "Season overrides cleared")
        st.rerun()


def sim_goalie(team):
    c = C.ctx(str(dt.date.today()))
    lu = c.lineup(team, C.overrides())
    return f"{c.names.get(lu['goalie'], '?')} · {c.goalie_sv(lu['goalie'], C.overrides()):.3f}"


TEAM_CSS = """<style>
.tbanner{display:flex;align-items:center;gap:16px;padding:10px 16px;margin:2px 0 10px;border:1px solid var(--line);
 border-radius:12px;background:var(--card)}
.tbn{font-size:1.45rem;font-weight:800}.tbs{color:var(--muted);font-size:.85rem}
.sov-row{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:6px 0 14px}
@media (max-width:900px){.sov-row{grid-template-columns:repeat(2,1fr)}}
.sov-k{border:1px solid var(--line);border-radius:10px;padding:10px 14px;background:var(--card)}
.sov-k .l{font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2)}
.sov-k .v{font-size:1.4rem;font-weight:700;color:var(--ink)} .sov-k .v.up{color:var(--green-ink)} .sov-k .v.dn{color:#c2410c}
.sov-k .d{font-size:.76rem;color:var(--ink2)}
</style>"""


# a box lacrosse floor: rounded boards, creases at both ends, offence on the left (the opponent's net)
COURT_CSS = """<style>
.crt {position:relative; width:100%; aspect-ratio:2.1/1; border-radius:18%/36%; overflow:hidden; container-type:inline-size;
  background:linear-gradient(90deg,#3d8a52,#367d4a 50%,#3d8a52); border:6px solid #e9edf1; box-shadow:0 0 0 1px #b7c0c8;}
.st-dark .crt {background:linear-gradient(90deg,#2b6a3c,#265e35 50%,#2b6a3c); border-color:#4a535c;}
.crt .ln {position:absolute; background:rgba(255,255,255,.8);}
.crt .mid {left:50%; top:0; bottom:0; width:2px;}
.crt .dl {top:0; bottom:0; width:2px; opacity:.55;} .crt .d1 {left:29.5%;} .crt .d2 {left:71.5%;}
.crt .cc {position:absolute; left:50%; top:50%; width:13%; aspect-ratio:1; transform:translate(-50%,-50%);
  border:2px solid rgba(255,255,255,.8); border-radius:50%;}
.crt .crease {position:absolute; top:50%; width:8%; aspect-ratio:1; transform:translateY(-50%);
  border:2px solid rgba(255,255,255,.85); border-radius:50%; background:rgba(255,255,255,.08);}
.crt .k1 {left:4%;} .crt .k2 {right:4%;}
.crt .zone {position:absolute; top:7px; font-size:.68rem; letter-spacing:.08em; text-transform:uppercase;
  color:rgba(255,255,255,.88); font-weight:700; transform:translateX(-50%);}
.crt .p {position:absolute; transform:translate(-50%,-50%); min-width:100px; max-width:132px; background:var(--card);
  border-radius:9px; padding:4px 7px 5px; box-shadow:0 2px 6px rgba(0,0,0,.25); text-align:center; line-height:1.15;}
.crt .p .n {font-size:.76rem; font-weight:700; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.crt .p .s {font-size:.68rem; color:var(--ink2); white-space:nowrap;}
.crt .p .pos {display:inline-block; font-size:.6rem; font-weight:700; color:#fff; border-radius:4px; padding:0 4px;
  margin-right:3px; vertical-align:1px;}
.crt .p.hurt {outline:2px solid #c0392b;} .crt .p.moved {outline:2px dashed #f0a020;}
@container (max-width: 820px) {.crt .p {min-width:0; max-width:15cqw; padding:2px 4px 3px;} .crt .p .n {font-size:.62rem;}
  .crt .p .s {font-size:.56rem;} .crt .p .pos {display:none;}}
@container (max-width: 560px) {.crt .p .s {display:none;}}
.crt-leg {display:flex; gap:14px; flex-wrap:wrap; font-size:.75rem; color:var(--ink2); margin:6px 0 2px;}
.crt-leg i {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:4px; vertical-align:-1px;}
</style>"""
COURT_COLOR = {"F": "#d9534f", "T": "#2a78d6", "D": "#34495e", "G": "#1d1d1b"}
# x % for each group's columns (two columns when the group is big); goalie in his crease on the right
COURT_X = {"F": (9, 22.5), "T": (36.5, 50.5), "D": (64.5, 78), "G": (92,)}


def court_html(team, c, ov, sov, ps, gs) -> str:
    """The projected depth chart on a box lacrosse floor: dressed runners by position with projected season points,
    and the starting goalie in his crease. Reflects the season depth chart and position overrides."""
    lu = c.lineup(team, ov)
    rr = c.runner_table(list(lu["runners"]), sov.get("pos") or {})
    nat = c.runner_table(list(lu["runners"])).pos.to_dict()
    sp = ps[ps.Team == team].set_index("player")
    gp_ = gs[gs.Team == team].set_index("player") if len(gs) else pd.DataFrame()
    inj = _inj_map(str(dt.date.today()), team)
    chips = []

    def chip(x, y, pos, name, sub, cls=""):
        short = name if len(name) <= 16 else name.split()[0][0] + ". " + " ".join(name.split()[1:])
        chips.append(f"<div class='p {cls}' style='left:{x}%;top:{y}%'><div class='n'><span class='pos' "
                     f"style='background:{COURT_COLOR[pos]}'>{pos}</span>{esc(short)}</div><div class='s'>{esc(sub)}</div></div>")

    for pos in ("F", "T", "D"):
        q = rr[rr.pos == pos].sort_values("pts", ascending=False)
        xs = COURT_X[pos] if len(q) > 4 else (sum(COURT_X[pos]) / 2,)
        n_rows = -(-len(q) // len(xs)) if len(q) else 0
        for i, (p, r_) in enumerate(q.iterrows()):
            row, col = divmod(i, len(xs))          # alternate columns so the best players spread across the zone
            in_row = min(len(xs), len(q) - row * len(xs))
            x = xs[col] if in_row == len(xs) else sum(xs) / len(xs)
            y = 100 * (row + 1) / (n_rows + 1)
            sea = sp.proj_pts.get(p, np.nan)
            sub = f"{r_.pts:.1f} pts/G" + (f" · {sea:.0f} szn" if pd.notna(sea) else "")
            cls = "hurt" if inj.get(p) in ("Out", "IR", "O") else ("moved" if nat.get(p) != pos else "")
            chip(x, y, pos, str(r_["name"]), sub, cls)
    g = lu.get("goalie")
    if g is not None and g == g:
        sv = c.goalie_sv(g, ov)
        gsv = gp_.proj_sv.get(g, np.nan) if "proj_sv" in gp_ else np.nan
        chip(COURT_X["G"][0] - 4, 50, "G", c.names.get(g, "?"), f"{sv:.3f} sv%" + (f" · {gsv:.0f} sv" if pd.notna(gsv) else ""))
    lines = ("<div class='ln mid'></div><div class='ln dl d1'></div><div class='ln dl d2'></div><div class='cc'></div>"
             "<div class='crease k1'></div><div class='crease k2'></div>"
             "<div class='zone' style='left:15%'>Offence</div><div class='zone' style='left:43.5%'>Transition</div>"
             "<div class='zone' style='left:82%'>Defence</div>")
    leg = "".join(f"<span><i style='background:{v}'></i>{n_}</span>"
                  for n_, v in zip(("Forward", "Transition", "Defence", "Goalie"), COURT_COLOR.values()))
    leg += ("<span><i style='outline:2px dashed #f0a020;background:none'></i>out of position</span>"
            "<span><i style='outline:2px solid #c0392b;background:none'></i>injured</span>")
    return (ui.CSS + COURT_CSS + f"<div class='crt'>{lines}{''.join(chips)}</div>"
            f"<div class='crt-leg'>{leg}<span>· per-game rating and projected season points</span></div>")


def season_overrides(team, c, ov, sov):
    with st.expander("How season changes work", icon=":material/help:"):
        st.markdown(SOV_HELP)
    team_strength_form(c, ov, team, scope="season", key=team)
    reserve_editor(team, c, ov, sov)
    idx = _player_index(C.ver())
    moves = sov.setdefault("moves", {})
    with st.form(f"sov_move_{team}", border=True):
        st.markdown(f"**Roster move: add a player to {team_name(team)}**")
        cand = idx[(idx.last_date >= pd.Timestamp("2022-01-01")) & (idx.pos != "G")].sort_values("name")
        who = st.selectbox("Player", cand.index.tolist(), format_func=lambda p: f"{cand.name[p]} · {cand.pos[p]} · "
                           f"{cand.team_now[p] if isinstance(cand.team_now[p], str) else 'no team'}", index=None, placeholder="Search")
        if st.form_submit_button("Move to " + team, icon=":material/swap_horiz:") and who is not None:
            moves[str(int(who))] = team
            C.save_overrides(ov, f"{cand.name[who]} → {team}")
            st.rerun()
    ro = c._roster(ov)
    ro = ro[ro.team == team]
    games = sov.setdefault("games", {})
    with st.form(f"sov_games_{team}", border=True):
        st.markdown("**Games missed** (remaining regular-season games a player will sit)")
        ids = [int(p) for p in ro.player.dropna()]
        gm = pd.DataFrame({"Player": [c.names.get(p, p) for p in ids], "Pos": [c.pos.get(p, "") for p in ids],
                           "Games missed": [float(games.get(str(p), 0)) for p in ids]}, index=ids)
        ed = st.data_editor(gm, hide_index=True, width="stretch", disabled=["Player", "Pos"], key=f"gm_{team}",
                            column_config={"Games missed": st.column_config.NumberColumn(min_value=0, max_value=18, step=1)})
        if st.form_submit_button("Save games missed", icon=":material/save:"):
            ed.index = gm.index
            for p in ed.index:
                v = float(ed.loc[p, "Games missed"])
                if v > 0:
                    games[str(p)] = v
                else:
                    games.pop(str(p), None)
            C.save_overrides(ov, "Games missed saved")
            st.rerun()
    mine = {p: t for p, t in moves.items()}
    if mine:
        st.markdown("**Roster moves saved**")
        for p, t in list(mine.items()):
            a, b = st.columns([4, 1])
            a.write(f"{C.ctx(str(dt.date.today())).names.get(int(p), p)} → {team_name(t)}")
            if b.button("Undo", key=f"undo_mv_{p}"):
                moves.pop(p, None)
                C.save_overrides(ov, "Move undone")
                st.rerun()
    if st.button("Clear all season overrides", icon=":material/delete_sweep:", key="sov_clear"):
        ov["season"] = {}
        C.save_overrides(ov, "Season overrides cleared")
        st.rerun()


def reserve_list(team) -> pd.DataFrame:
    rs = C.tables().get("roster_status")
    if rs is None or rs.empty:
        return pd.DataFrame()
    return rs[rs.team == team].sort_values(["list", "name"])


def reserve_editor(team, c, ov, sov):
    """Players whose rights the team holds but who aren't on the active roster (hold outs, protected, suspended).
    Ticking Active puts them in the projected lineup for the rest of the season (replacing the lowest-rated
    runner at their position) and into the season totals."""
    rs = reserve_list(team)
    if rs.empty:
        return
    act = sov.setdefault("activate", {})
    pos_ov = sov.setdefault("pos", {})
    ids = [int(p) for p in rs.player]
    df = pd.DataFrame({"Player": rs.name.to_numpy(), "List": rs.list.to_numpy(),
                       "Since": pd.to_datetime(rs.date).dt.strftime("%b %d").to_numpy(),
                       "NLL games": [int(c.RR.gp.get(p, 0) or 0) if p in c.RR.index else 0 for p in ids],
                       "Pos": [pos_ov.get(str(p)) or (c.pos.get(p) if isinstance(c.pos.get(p), str) else "F") for p in ids],
                       "Active": [act.get(str(p)) == team for p in ids]}, index=ids)
    with st.form(f"sov_reserve_{team}", border=True):
        st.markdown(f"**Reserve lists: rights held by {team_name(team)}, not on the active roster**")
        st.caption("From the official NLL transactions log. Tick **Active** if you expect a player back this season: "
                   "he goes into the projected lineup (replacing the lowest-rated runner at his position) and the season "
                   "totals. Players with no NLL games start at the position's newcomer rating; set the position.")
        ed = st.data_editor(df, hide_index=True, width="stretch", key=f"rs_{team}", disabled=["Player", "List", "Since", "NLL games"],
                            column_config={"Pos": st.column_config.SelectboxColumn(options=["F", "T", "D"], width="small"),
                                           "Active": st.column_config.CheckboxColumn(width="small"),
                                           "NLL games": st.column_config.NumberColumn(help="Games in the last four seasons")})
        if st.form_submit_button("Save reserve players", icon=":material/save:"):
            ed.index = df.index
            for p in ed.index:
                if bool(ed.loc[p, "Active"]):
                    act[str(p)] = team
                else:
                    act.pop(str(p), None)
                if p >= 95_000_000 or not isinstance(c.pos.get(p), str):
                    pos_ov[str(p)] = ed.loc[p, "Pos"]
                elif ed.loc[p, "Pos"] != c.pos.get(p):
                    pos_ov[str(p)] = ed.loc[p, "Pos"]
                else:
                    pos_ov.pop(str(p), None)
            C.save_overrides(ov, "Reserve players saved")
            st.rerun()


def league_overview(sim):
    import altair as alt
    T = sim["table"]
    d = T.assign(Team=T.team.map(team_name))
    ch = alt.Chart(d).mark_circle(size=260, opacity=.85).encode(
        x=alt.X("xg_for:Q", title="Expected goals for / game", scale=alt.Scale(zero=False)),
        y=alt.Y("xg_against:Q", title="Expected goals against / game (lower = better)", scale=alt.Scale(zero=False, reverse=True)),
        color=alt.Color("team:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values())), legend=None),
        tooltip=["Team", alt.Tooltip("xg_for:Q", format=".2f"), alt.Tooltip("xg_against:Q", format=".2f"),
                 alt.Tooltip("proj_w:Q", format=".1f", title="Proj W")])
    txt = ch.mark_text(dy=-14, fontSize=11).encode(text="team:N", color=alt.value(MUTED))
    st.altair_chart((ch + txt).properties(height=420), width="stretch")
    st.caption("Current lineups and goalies against a league-average opponent. Top-right = strong attack and defence.")


# ================================================================ LEAGUE
def page_leaders():
    ui.header("League leaders", kicker="League", sub="Season stat leaders, per-game rates and goalie leaders", meta=fresh())
    C.sidebar_status()
    T = C.tables()
    yrs = sorted(T["games"].season.unique(), reverse=True)
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.2, 1])
    yr = c1.selectbox("Season", yrs, format_func=lambda s: f"{s - 1}-{str(s)[2:]}", key="ld_yr")
    phase = c2.segmented_control("Games", ["Regular", "Playoffs"], default="Regular", key="ld_ph") or "Regular"
    rate = c3.segmented_control("Show", ["Totals", "Per game"], default="Totals", key="ld_rate") or "Totals"
    gp_min = c4.number_input("Min GP", 0, 18, 3 if yr == C.CURRENT_SEASON else 8, key=f"ld_gp_{yr}")
    pg = T["player_games"]
    x = pg[(pg.season == yr) & (pg.playoffs == (phase == "Playoffs"))]
    nm = T["players"].set_index("player").name
    a = x.groupby("player").agg(Team=("team", "last"), Pos=("pos", "last"), GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"),
                                PTS=("pts", "sum"), SOG=("sog", "sum"), LB=("lb", "sum"), CTO=("cto", "sum"), TO=("to", "sum"),
                                PIM=("pim", "sum"), PPG=("ppg", "sum"), BLK=("blk", "sum"))
    a = a[a.GP >= gp_min]
    a.insert(0, "Player", a.index.map(nm))
    a["Sh%"] = (100 * a.G / a.SOG.replace(0, np.nan)).round(1)
    if rate == "Per game":
        for col in ["G", "A", "PTS", "SOG", "LB", "CTO", "TO", "PIM", "PPG", "BLK"]:
            a[col] = (a[col] / a.GP).round(2)
    tab1, tab2, tab3 = st.tabs(["Leaders", "All players", "Goalies"])
    with tab1:
        cols = ui.flow(3, 300, key="lleaders")
        for i, (col_, lab) in enumerate([("PTS", "Points"), ("G", "Goals"), ("A", "Assists"), ("SOG", "Shots on goal"),
                                         ("LB", "Loose balls"), ("CTO", "Caused turnovers")]):
            with cols[i % 3]:
                st.markdown(f"##### {lab}")
                y = a.nlargest(10, col_)
                st.dataframe(y[["Player", "Team", "GP", col_]], hide_index=True, width="stretch")
    with tab2:
        pos = st.multiselect("Position", ["F", "T", "D"], placeholder="All", key="ld_pos")
        y = a[a.Pos.isin(pos)] if pos else a
        st.dataframe(y.sort_values("PTS", ascending=False), hide_index=True, width="stretch", height=700,
                     column_config={"Player": st.column_config.TextColumn(pinned=True, width=170)})
    with tab3:
        gg = T["goalie_games"]
        y = gg[(gg.season == yr) & (gg.playoffs == (phase == "Playoffs"))]
        b = y.groupby("player").agg(Team=("team", "last"), GP=("game_id", "nunique"), W=("win", "sum"), L=("loss", "sum"),
                                    MIN=("sec", lambda s: s.sum() / 60), SA=("sf", "sum"), SV=("sv", "sum"), GA=("ga", "sum"))
        b = b[b.MIN >= 60 * max(gp_min // 2, 1)]
        b.insert(0, "Goalie", b.index.map(nm))
        b["SV%"] = (b.SV / b.SA).round(3)
        b["GAA"] = (b.GA / b.MIN * 60).round(2)
        b["MIN"] = b.MIN.round(0)
        st.dataframe(b.sort_values("SV%", ascending=False), hide_index=True, width="stretch")


def page_team_stats():
    ui.header("Team stats", kicker="League", sub="Every team's record and box-score profile, with league ranks", meta=fresh())
    C.sidebar_status()
    yrs = sorted(C.tables()["games"].season.unique(), reverse=True)
    c1, c2 = st.columns([1, 1])
    yr = c1.selectbox("Season", yrs, format_func=lambda s: f"{s - 1}-{str(s)[2:]}", key="ts_yr")
    po = (c2.segmented_control("Games", ["Regular", "Playoffs"], default="Regular", key="ts_po") or "Regular") == "Playoffs"
    ts = team_stats(int(yr), C.ver(), po)
    if ts.empty:
        st.info("No games.")
        return
    out = ts.assign(Team=ts.team.map(team_name), **{"": ts.team.map(C.LOGO)}).rename(columns={"GF_G": "GF/G", "GA_G": "GA/G", "SOG_G": "SOG/G", "SA_G": "SA/G",
                                                               "Sh": "Sh%", "SvPct": "SV%", "LB_G": "LB/G", "TO_G": "TO/G",
                                                               "CTO_G": "CTO/G", "PIM_G": "PIM/G", "FO": "FO%"})
    cols = ["", "Team", "GP", "W", "L", "OTL", "Home", "Away", "GF", "GA", "GD", "GF/G", "GA/G", "SOG/G", "SA/G", "Sh%", "SV%",
            "LB/G", "TO/G", "CTO/G", "PIM/G", "PPG", "PPGA"]
    st.dataframe(out[cols], hide_index=True, width="stretch", height=ui.fit_height(len(out)), column_config={
        "Team": st.column_config.TextColumn(pinned=True, width=170), "": LOGO_COL, "GD": st.column_config.NumberColumn(format="%+d"),
        **{c: st.column_config.NumberColumn(format="%.2f") for c in ["GF/G", "GA/G"]},
        **{c: st.column_config.NumberColumn(format="%.1f") for c in ["SOG/G", "SA/G", "Sh%", "LB/G", "TO/G", "CTO/G", "PIM/G"]},
        "SV%": st.column_config.NumberColumn(format="%.3f")})
    import altair as alt
    d = out.copy()
    st.markdown("##### Shots for vs shots against per game")
    ch = alt.Chart(d).mark_circle(size=240, opacity=.85).encode(
        x=alt.X("SOG/G:Q", scale=alt.Scale(zero=False)), y=alt.Y("SA/G:Q", scale=alt.Scale(zero=False, reverse=True)),
        color=alt.Color("team:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values())), legend=None),
        tooltip=["Team", "SOG/G", "SA/G", "GF/G", "GA/G"])
    st.altair_chart((ch + ch.mark_text(dy=-13, fontSize=11).encode(text="team:N", color=alt.value(MUTED))).properties(height=380), width="stretch")
    st.caption("PP goals from the scoring summary. Team shot volume for and against repeats well within a season (split-half 0.5).")


def page_results():
    ui.header("Results", kicker="League", sub="Every finished game with the model's pre-game numbers (projected with only "
                                              "the games before it), box score one click away", meta=fresh())
    C.odds_toggle()
    C.sidebar_status()
    rg = C.lake("retro_games")
    g = C.tables()["games"]
    yrs = sorted(g.season.unique(), reverse=True)
    c1, c2, c3, c4 = st.columns([1, 1.6, 1.4, 1.2])
    yr = c1.selectbox("Season", yrs, format_func=lambda s: f"{s - 1}-{str(s)[2:]}", key="rs_yr")
    teams = c2.multiselect("Teams", sorted(set(g[g.season == yr].home)), placeholder="All teams", key="rs_teams", format_func=team_name)
    mode = c3.segmented_control("Projection lineups", ["Players who dressed", "Projected lineup"], default="Players who dressed",
                                key="rs_mode") or "Players who dressed"
    phase = c4.segmented_control("Games", ["All", "Regular", "Playoffs"], default="All", key="rs_ph") or "All"
    x = g[g.season == yr].copy()
    if teams:
        x = x[x.home.isin(teams) | x.away.isin(teams)]
    if phase != "All":
        x = x[x.playoffs == (phase == "Playoffs")]
    x = x.sort_values("date", ascending=False)
    r = rg[(rg["mode"] == ("actual" if mode.startswith("Players") else "projected"))].set_index("game_id") if len(rg) else pd.DataFrame()
    has = x.game_id.isin(r.index) if len(r) else pd.Series(False, index=x.index)
    if has.any():
        y = x[has].copy()
        rr = r.loc[y.game_id]
        y["p_home"] = rr.p_home.to_numpy()
        y["xh"], y["xa"], y["et"] = rr.xg_home.to_numpy(), rr.xg_away.to_numpy(), rr.exp_total.to_numpy()
        hw = (y.hg > y.ag).astype(int)
        a, b, c, d = st.columns(4)
        a.metric("Games with projections", len(y))
        b.metric("Winner picked", f"{((y.p_home > .5) == (hw == 1)).mean():.0%}")
        c.metric("Win-prob score", f"{((y.p_home - hw) ** 2).mean():.3f}", help="Brier score: 0.250 = coin flip; lower is better")
        d.metric("Avg miss on total", f"{((y.hg + y.ag) - y.et).abs().mean():.1f} goals")
    out = pd.DataFrame({"Date": x.date.dt.strftime("%a %b %d").to_numpy(), "A": x.away.map(C.LOGO).to_numpy(),
                        "H": x.home.map(C.LOGO).to_numpy(), "Game": (x.away + " @ " + x.home).to_numpy(),
                        "Final": (x.ag.astype(int).astype(str) + " – " + x.hg.astype(int).astype(str)).to_numpy()
                                 + np.where(x.ot, " OT", ""),
                        "Round": np.where(x.playoffs, x["round"].fillna("PO"), "")}, index=x.game_id.to_numpy())
    if has.any():
        out["Proj"] = [f"{r.xg_away[i]:.1f} – {r.xg_home[i]:.1f}" if i in r.index else "" for i in x.game_id]
        out["Home win %"] = [r.p_home[i] if i in r.index else np.nan for i in x.game_id]
        out["Model pick"] = [("✓ " if (r.p_home[i] > .5) == (hg > ag) else "✗ ") + (h if r.p_home[i] > .5 else a_)
                             if i in r.index else "" for i, h, a_, hg, ag in zip(x.game_id, x.home, x.away, x.hg, x.ag)]
        out["Proj total"] = [r.exp_total[i] if i in r.index else np.nan for i in x.game_id]
        out["Total"] = (x.hg + x.ag).to_numpy()
        out["Goalies"] = [f"{r.away_goalie[i]} / {r.home_goalie[i]}" if i in r.index else "" for i in x.game_id]
    out, cfg = pct_cols(out, [c for c in ["Home win %"] if c in out])
    cfg["Proj total"] = st.column_config.NumberColumn(format="%.1f")
    if not x.playoffs.any():
        out = out.drop(columns="Round")
    cfg["A"] = st.column_config.ImageColumn("", width=32, help="Away")
    cfg["H"] = st.column_config.ImageColumn("", width=32, help="Home")
    ev = st.dataframe(out, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(out))), column_config=cfg,
                      on_select="rerun", selection_mode="single-row", key=f"rs_tbl_{yr}")
    st.caption("Select a row to see its box score and projected vs actual. Projections before this season use today's model "
               "code with each game's prior data (a backtest); this season's games also have the frozen pre-game record on History.")
    sel = ev.selection.rows if ev and ev.selection else []
    if sel:
        gid = int(out.index[sel[0]])
        gm = x.set_index("game_id").loc[gid]
        st.markdown(f"#### {team_name(gm.away)} {int(gm.ag)} @ {team_name(gm.home)} {int(gm.hg)}{' (OT)' if gm.ot else ''} · "
                    f"{gm.date:%b %d, %Y}")
        t1, t2 = st.tabs(["Box score", "Projected vs actual"])
        with t1:
            box_score(gid, gm.home, gm.away)
        with t2:
            rp = C.lake("retro_players")
            rp = rp[(rp.game_id == gid) & (rp["mode"] == ("actual" if mode.startswith("Players") else "projected"))]
            if rp.empty:
                st.info("No projection stored for this game (run `python -m nll.retro` for that season).")
            else:
                box, gbox = actual_box(gid)
                a_ = box.set_index("player")
                sk = rp[rp.Pos != "G"].copy()
                for s in ["pts", "g", "a", "sog", "lb"]:
                    sk[f"{SHORT[s]} act"] = sk.player.map(a_[s])
                st.dataframe(pd.DataFrame({"Team": sk.Team, "Pos": sk.Pos, "Player": sk.Player,
                                           **{k: v for s in ["pts", "g", "a", "sog", "lb"] for k, v in
                                              ((f"{SHORT[s]} proj", sk[s].round(2)), (f"{SHORT[s]} act", sk[f"{SHORT[s]} act"]))}}),
                             hide_index=True, width="stretch", height=ui.fit_height(len(sk)))


# ================================================================ RESEARCH
def backtest_lines(p: pd.DataFrame) -> pd.DataFrame:
    """Backtest player rows (pts_3 = P(3+) columns) -> one row per rung in the prop-grading layout."""
    if p is None or p.empty:
        return pd.DataFrame()
    pg = C.tables()["player_games"]
    sk = p[p.Pos != "G"].merge(pg[["game_id", "player", "g", "a", "pts", "sog", "lb", "fow"]], on=["game_id", "player"],
                               suffixes=("_p", ""), how="inner")
    out = []
    for col in [c for c in sk.columns if "_" in c and c.split("_")[0] in ("pts", "g", "a", "sog", "lb", "fow")
                and c.split("_")[1].isdigit()]:
        s_, k = col.split("_")[0], int(col.split("_")[1])
        q = sk[["date", "game_id", "player", "Player", "Team", "Opp", "Pos", col, s_]].dropna()
        q = q[(q[col] > .03) & (q[col] < .97)]
        out.append(pd.DataFrame({"date": q.date, "game_id": q.game_id, "player": q.player, "Player": q.Player,
                                 "Team": q.Team, "Opp": q.Opp, "Pos": q.Pos, "stat": s_, "line": k - .5, "balanced": False,
                                 "p_over": q[col].astype(float), "actual": q[s_].astype(float),
                                 "over": (q[s_] >= k).astype(int)}))
    full = pg.groupby(["game_id", "player"])[["g", "a", "pts", "sog", "lb", "cto", "to", "pim", "fow"]].sum()
    for s_ in ("pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow"):     # balanced lines (stored since the Dec 2026 rebuild)
        if f"{s_}_line" not in p:
            continue
        q = p[(p.Pos != "G") & p[f"{s_}_line"].notna()].join(full[s_].rename("act"), on=["game_id", "player"]).dropna(subset=["act"])
        out.append(pd.DataFrame({"date": q.date, "game_id": q.game_id, "player": q.player, "Player": q.Player,
                                 "Team": q.Team, "Opp": q.Opp, "Pos": q.Pos, "stat": s_, "line": q[f"{s_}_line"],
                                 "balanced": True, "p_over": q[f"{s_}_pline"].astype(float), "actual": q.act.astype(float),
                                 "over": (q.act > q[f"{s_}_line"]).astype(int)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def page_history():
    ui.header("History", kicker="Research", sub="Live record (projections frozen before each game by the refresh job) and the "
                                                "reproducible backtest, graded against results", meta=fresh())
    C.odds_toggle()
    C.sidebar_status()
    live = C.lake("graded_games")
    rg = C.lake("retro_games")
    rp = C.lake("retro_players")
    srcs = (["Frozen pre-game (live)"] if len(live) else []) + (["Backtest (players who dressed)", "Backtest (projected lineups)"] if len(rg) else [])
    if not srcs:
        st.info("Nothing graded yet.")
        return
    src = st.segmented_control("Record", srcs, default=srcs[0], key="h_src") or srcs[0]
    if src.startswith("Frozen"):
        g = live.rename(columns={"exp_total": "et"})
        p = C.lake("graded_props")
        st.info("Projections saved up to 30 hours before each game by the refresh workflow, never edited afterwards.",
                icon=":material/lock:")
    else:
        m = "actual" if "dressed" in src else "projected"
        g = rg[rg["mode"] == m].rename(columns={"exp_total": "et"})
        p = rp[rp["mode"] == m]
        st.info("Every game projected by today's model using only the games before it"
                + (", with the players who actually dressed." if m == "actual" else
                   ", with the lineup it would have projected that morning (last game + injury report)."), icon=":material/science:")
    seasons = sorted(g.season.unique(), reverse=True) if "season" in g else []
    if seasons:
        season = st.segmented_control("Season", seasons, default=seasons[0], format_func=lambda s: f"{s - 1}-{str(s)[2:]}",
                                      key=f"h_season_{src}") or seasons[0]
        g = g[g.season == season]
        p = p[p.game_id.isin(g.game_id)]
    hw = (g.hg > g.ag).astype(int)
    a, b, c, d = st.columns(4)
    a.metric("Games graded", len(g))
    b.metric("Winner picked", f"{((g.p_home > .5) == (hw == 1)).mean():.0%}")
    c.metric("Win-prob score", f"{((g.p_home - hw) ** 2).mean():.3f}", help="Brier: 0 = perfect, 0.250 = coin flip")
    d.metric("Avg miss on total", f"{((g.hg + g.ag) - g.et).abs().mean():.1f} goals")
    t1, t2, t3, t4 = st.tabs(["Games", "Player props", "Calibration", "Prop grading"])
    with t4:
        if src.startswith("Frozen"):
            Lg = C.lake("graded_lines")
            if len(Lg) and "season" in Lg and seasons:
                Lg = Lg[Lg.game_id.isin(g.game_id)]
            note = "Final pre-game prices: the last save before each game started, with the overrides saved at that time."
        else:
            Lg = backtest_lines(p)
            note = ("Backtest prices: today's model on past games using only earlier data. Balanced lines are stored "
                    "from 2025-26 on; earlier seasons have the ladder lines only (use Every line).")
        propgrade.render(Lg, LONG, key="pg_" + ("live" if src.startswith("Frozen") else "bt"), source_note=note)
    with t1:
        st.dataframe(pd.DataFrame({"Date": pd.to_datetime(g.date).dt.strftime("%Y-%m-%d"), "Game": g.away + " @ " + g.home,
                                   "Proj": g.xg_away.round(1).astype(str) + " – " + g.xg_home.round(1).astype(str),
                                   "Final": g.ag.astype(int).astype(str) + " – " + g.hg.astype(int).astype(str),
                                   "Home win %": (g.p_home * 100).round(), "Proj total": g.et.round(1), "Total": g.hg + g.ag})
                     .sort_values("Date", ascending=False), hide_index=True, width="stretch",
                     column_config={"Home win %": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)})
    with t2:
        if p.empty:
            st.info("No player results yet.")
        else:
            pg = C.tables()["player_games"]
            sk = p[p.Pos != "G"].merge(pg[["game_id", "player", "g", "a", "pts", "sog", "lb", "fow"]], on=["game_id", "player"],
                                       suffixes=("_p", ""), how="inner")
            rows = []
            for s, ks in {"pts": (3, 5, 7), "g": (1, 2, 3, 4), "a": (2, 3, 4), "sog": (5, 8, 10), "lb": (4, 6),
                          "fow": (8, 10, 12, 14)}.items():
                for k in ks:
                    col = f"{s}_{k}" if f"{s}_{k}" in sk else f"{s}_o{k - .5:g}"
                    if col not in sk:
                        continue
                    pr_ = sk[col].astype(float)
                    y = (sk[s] >= k).astype(float)
                    top = pr_ >= pr_.quantile(.9)
                    rows.append({"Prop": f"o{k - .5:g} {SHORT[s]}", "Players": len(sk), "Model": pr_.mean(), "Actual": y.mean(),
                                 "Top 10% model": pr_[top].mean(), "Top 10% actual": y[top].mean(),
                                 "Brier": float(((pr_ - y) ** 2).mean())})
            t = pd.DataFrame(rows)
            t, cfg = pct_cols(t, ["Model", "Actual", "Top 10% model", "Top 10% actual"])
            cfg["Brier"] = st.column_config.NumberColumn(format="%.3f")
            st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
            mae = {LONG[s]: (sk[f"{s}_p"] - sk[s]).abs().mean() for s in ["pts", "g", "a", "sog", "lb"] if f"{s}_p" in sk}
            corr = {LONG[s]: np.corrcoef(sk[f"{s}_p"], sk[s])[0, 1] for s in ["pts", "g", "a", "sog", "lb"] if f"{s}_p" in sk}
            st.dataframe(pd.DataFrame({"Stat": list(mae), "Avg miss": list(mae.values()), "Correlation": list(corr.values())}),
                         hide_index=True, column_config={"Avg miss": st.column_config.NumberColumn(format="%.2f"),
                                                         "Correlation": st.column_config.NumberColumn(format="%.3f")})
    with t3:
        import altair as alt
        d = pd.DataFrame({"pred": g.p_home, "hit": hw})
        d["bin"] = pd.cut(d.pred, [0, .3, .4, .45, .5, .55, .6, .7, 1])
        b_ = d.groupby("bin", observed=True).agg(pred=("pred", "mean"), hit=("hit", "mean"), n=("hit", "size")).reset_index(drop=True)
        line = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(strokeDash=[4, 4], color=MUTED).encode(x="x:Q", y="x:Q")
        pts = alt.Chart(b_).mark_circle(color=PROJ).encode(
            x=alt.X("pred:Q", title="Model home win probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("hit:Q", title="Home teams that won", scale=alt.Scale(domain=[0, 1])), size=alt.Size("n:Q", legend=None),
            tooltip=[alt.Tooltip("pred:Q", format=".0%"), alt.Tooltip("hit:Q", format=".0%"), "n"])
        st.altair_chart((line + pts).properties(height=360), width="stretch")
        st.caption("Points on the dashed line = calibrated. Small samples wander; the 2016-2026 backtest on How it works has 1,074 games.")


def page_model():
    ui.header("How it works", kicker="Research", sub="Data, model, accuracy and what to keep an eye on", meta=fresh())
    C.sidebar_status()
    m = C.meta()
    if m:
        st.caption(f"Data built {pd.Timestamp(m['built']):%Y-%m-%d %H:%M} UTC · nllstats.com snapshot {m.get('nllstats_stamp')} · "
                   f"{int(m['games']):,} games since 2006 · {int(m.get('live_filled', 0))} recent games from nll.com box scores")
    t1, t2, t3, t4 = st.tabs(["Model", "Data", "Accuracy", "Glossary"])
    with t1:
        st.markdown(MODEL_MD)
    with t2:
        st.markdown(DATA_MD)
    with t3:
        bt = C.lake("backtest_summary")
        if len(bt):
            st.dataframe(bt, hide_index=True, width="stretch")
        st.markdown(ACC_MD)
    with t4:
        st.markdown(GLOSSARY_MD)


MODEL_MD = """
#### 1 · Player ratings
Per-game rates over the last four seasons (one-year half-life), pulled toward the position average (Forward /
Transition / Defence) by how repeatable each stat is: **shots** barely (year-to-year r 0.79), **shooting %** hard (r
0.10-0.16: 200 shots of average added), **assists** moderately, **loose balls / caused turnovers / turnovers / PIM**
moderately. A player with no NLL games starts at 80% of his position's average. Goalies: **save %** with 700 shots
of league average added (r 0.21 year to year); unknown goalies start one point below average.

#### 2 · Team ratings
A recency-weighted fit of goals for and against with home floor (two-year half-life), and a **shots-allowed factor**
(team defence without the goalie, shrunk) - team shots for and against repeat well within a season.

#### 3 · Expected goals per team
A log-linear Poisson model fitted on 2016-2026 games, each predicted only from data before it:
`log goals = b0 + b1·log(team score rating) + b2·log(dressed lineup's goal rate, scaled to the scoring level)
+ b3·log(opposing goalie's goals-allowed rate vs league) + b4·log(opposing shots-allowed factor) + b5·home`.
The lineup and the opposing goalie matter most; home floor is worth about 0.2 goals now (it was 0.5-1.2 in the
2000s). Your team adjustments are added on top in goals.

#### 4 · Simulation
10,000 games: regulation scores are independent Poisson (measured home-away correlation 0.03) with extra weight on
ties so overtime happens as often as it does (about 11%); OT is sudden death (home wins 51%) and adds a goal to the
winner. In every simulated game the team's goals are split over the dressed runners by **share = goal rating^1.15**
(the exponent fitted so stars' big games show up as often as they really do), assists the same way (1.56 assists per
goal), shots from team shot volume (lineup shot rating × opposing defence). Goalie saves = opponent shots − goals.
Every prop, line and total comes from the same simulations, so they agree with each other.

**Faceoffs:** a draw opens each quarter and follows every goal, so draws per team-game = 4.3 + 0.98 × regulation
goals (+1 in OT), fitted on 2022-2026 box scores. Each team's draws go to its dressed takers by their recent share;
each draw is won by log5 of the two takers' FO% (FO% shrunk by 20 draws toward 45%; it repeats season to season,
r 0.77). Validated walk-forward on 2025 and 2026: projected faceoff wins within 0.2-0.4 of actual per taker-game,
balanced-line over priced 50% vs 48-51% actual.
**Quarters and goal order:** regulation goals split over Q1-Q4 by their historical share; the first and last goal
come from the simulated quarter scores (the OT winner is always the last goal), the scorer drawn from that team's
simulated goals. Same-game parlays are priced on the same simulations, so correlated legs are priced together.

#### 5 · Lineups
Default: the team's most recent dressed lineup (90.5% of runners carry over game to game; the starting goalie
86%) minus players listed **Out** or **Doubtful** on the latest NLL injury report, refilled from the current roster
with the best projected player at the same position. Questionable players stay in. Finished games default to the
players who actually dressed (switch in the sidebar). Everything can be changed on **Lineups**.

#### 6 · Season
10,000 simulations of the remaining schedule with current lineups and a team-strength shock per simulated season
(strength forecasts are only loosely right). Playoffs (2024- format): top 8; quarterfinals one game at the higher
seed; semifinals re-seeded and the Final best of three.
"""

DATA_MD = """
| Source | Used for | Coverage |
|---|---|---|
| **nllstats.com** database (fan-run, refreshed about weekly) | History: every player's game line, goals with time/assists/PP/SH/EN, penalties, positions | 2006 onwards (about 2,100 games, 73,000 player-games) |
| **nll.com box scores** | Official box scores for games newer than the nllstats snapshot; cross-checks | 2022-23 onwards |
| **NLL schedule feed** | Schedule, results, playoff rounds | all seasons |
| **nll.com players page** | Current rosters, positions, numbers, photos | current |
| **NLL weekly injury report** | Out / Doubtful / Questionable | 2025-26 playoffs onwards |

**Checks:** player goals add up to the final score in 99.9% of games; nllstats and nll.com agree on 98.6% of team goal
totals and 96% of team shot totals (assists, loose balls and turnovers run about 2% higher in nllstats, which appears
to use corrected game sheets). **Faceoffs** are recorded per player from 2022-23 on (earlier seasons partly).
**Not available anywhere:** possessions, shot locations, time on floor, announced lineups. **Refresh:** a GitHub Action every 3 hours (results, box scores, rosters, injury
report), freezing each game's projection before it starts for the History page.
"""

ACC_MD = """
**Why NLL game lines can't get very sharp:** real differences between teams are small (true team-strength spread about
1.5 goals) against about 4.5 goals of game-to-game randomness, so even a perfect model's margin correlates with the
actual margin only about 0.33. Scores alone reach 0.26; this model reaches 0.30. Win probabilities are calibrated
(favourites at 60-65% win about 62%) and projected totals averaged 23.1 vs 23.0 actual.

**Players are far more predictable:** projected vs actual points correlate about 0.73 and shots 0.83; stars' tails
(top 10% of 4+ goal chances) 26% projected vs 25% actual.

**Keep an eye on:** the scoring level (falling: about 23 goals a game in 2023-25, 21.5 in 2025-26, re-estimated from
the last 200 days); goalie starts (no official feed); nllstats.com is one fan-run source (nll.com fills and checks
recent games).
"""

GLOSSARY_MD = """
- **F / T / D / G** forward, transition, defence, goalie. **LB** loose balls, **CTO** caused turnovers, **TO**
  turnovers, **PIM** penalty minutes, **SOG** shots on goal, **PP / SH / EN** power play, shorthanded, empty net.
- **oX.5** true probability of the over on X.5 (X+1 or more). **FOW** faceoff wins, **FO%** faceoff win %.
- **True odds** the American price with no margin implied by the model's probability.
- **Rating** projected margin per game vs an average team on a neutral floor.
- **xGF / xGA** expected goals for / against per game against a league-average opponent with current lineups.
- **Save % rating** the goalie's save % pulled toward league average by sample size.
"""


# ================================================================ NAVIGATION
_start = os.environ.get("APP_PAGE", "slate")
SECTIONS = {
    "Today": [("slate", page_slate, "Slate", ":material/calendar_today:"),
              ("game", page_game, "Game", ":material/sports:"),
              ("props", page_props, "Props", ":material/format_list_numbered:"),
              ("lineups", page_lineups, "Lineups", ":material/groups:"),
              ("player", page_player, "Player", ":material/person_search:"),
              ("trends", page_trends, "Trends", ":material/trending_up:")],
    "Season": [("standings", page_standings, "Standings", ":material/leaderboard:"),
               ("playoffs", page_playoffs, "Playoffs", ":material/emoji_events:"),
               ("season", page_season_players, "Player totals", ":material/person:"),
               ("teams", page_teams, "Teams", ":material/groups_3:")],
    "League": [("results", page_results, "Results", ":material/scoreboard:"),
               ("leaders", page_leaders, "Leaders", ":material/military_tech:"),
               ("team_stats", page_team_stats, "Team stats", ":material/table_chart:")],
    "Research": [("history", page_history, "History", ":material/history:"),
                 ("model", page_model, "How it works", ":material/info:")],
}
PAGES = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
         for items in SECTIONS.values() for k, f, t, ic in items}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
