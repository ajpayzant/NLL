"""Home: the state of the current season (standings leaders, standout players, stat leaders, next games) and where
to go next."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import TEAM_NAME, logo

P.init_page("NLL Analytics", "Player and team history for the National Lacrosse League: results, box scores, "
            "ratings and leaders since 2005-06.", kicker="League")

season = D.latest_completed_season()
g = D.games()
sched = D.lake("schedule")
cur = g[g.season == season]
n_sched = int((sched.season == season).sum()) if len(sched) else len(cur)
ts = D.team_seasons()
t = ts[ts.season == season].sort_values(["win_pct", "diff_g"], ascending=False)
ps = D.player_seasons()
ps = ps[ps.season == season]

k = st.columns(4)
with k[0]:
    P.stat_card("Season", D.season_label(season), sub=f"{len(cur[~cur.playoffs])} of {n_sched} regular-season games played")
with k[1]:
    P.stat_card("Seasons covered", f"{g.season.nunique()}", sub=f"{D.season_label(g.season.min())} to {D.season_label(season)}")
with k[2]:
    P.stat_card("Players", f"{D.player_games().player.nunique() + D.goalie_games().player.nunique():,}",
                sub=f"{len(D.player_games()):,} runner game lines")
with k[3]:
    gpg = (cur.hg + cur.ag).mean()
    prev = g[g.season == season - 1]
    P.stat_card("Goals per game", f"{gpg:.1f}", sub=f"{(gpg - (prev.hg + prev.ag).mean()):+.1f} vs {D.season_label(season - 1)}")

if len(t):
    P.section(f"{D.season_label(season)} at a glance", "Best in the league on each side of the ball so far.")
    picks = [("Best record", t.iloc[0], lambda r: f"{int(r.w)}-{int(r.l)} · {r.diff_g:+.1f} goals/game"),
             ("Best offence", t.sort_values("gf_g", ascending=False).iloc[0], lambda r: f"{r.gf_g:.1f} goals/game"),
             ("Best defence", t.sort_values("ga_g").iloc[0], lambda r: f"{r.ga_g:.1f} goals allowed/game"),
             ("Best goaltending", t.sort_values("sv_pct", ascending=False).iloc[0], lambda r: f"save % {r.sv_pct:.3f}")]
    cols = st.columns(4)
    for c, (lab, r, f) in zip(cols, picks):
        with c:
            P.stat_card(lab, TEAM_NAME.get(r.team, r.team).split()[-1] if r.team != "LV" else "Desert Dogs",
                        sub=f"{TEAM_NAME.get(r.team, r.team)} · " + f(r), team=r.team)

# champion of the last finished season
fin = g[(g.season == season - 1) & g.playoffs].sort_values("date")
if len(fin):
    last = fin.iloc[-1]
    won = last.home if last.hg > last.ag else last.away
    lost = last.away if won == last.home else last.home
    st.markdown(f"<div class='stat-card' style='margin:.4rem 0 1rem 0'><div class='stat-label'>{D.season_label(season - 1)} "
                f"NLL champion</div><div class='stat-value'>{logo(won, 30)} {TEAM_NAME.get(won, won)}</div><div class='stat-sub'>"
                f"clinched against {TEAM_NAME.get(lost, lost)} {int(max(last.hg, last.ag))}-{int(min(last.hg, last.ag))} on "
                f"{last.date:%b %d, %Y}</div></div>", unsafe_allow_html=True)

board, _, _ = D.ratings()
team_gp = (cur.groupby("home").size().add(cur.groupby("away").size(), fill_value=0).median()) if len(cur) else 0
rs = season if team_gp >= 4 else season - 1        # too early in a season: last season's board
cs = g[g.season == rs]
min_g = max(1, int(0.5 * cs.groupby("home").size().add(cs.groupby("away").size(), fill_value=0).median())) if len(cs) else 1
b = board[(board.season == rs) & (board.gp >= min_g)].sort_values("gar_g", ascending=False)
if len(b):
    P.section(f"Top players of {D.season_label(rs)}", "By GAR: goals added per game above a replacement player at the "
              f"same position ({min_g}+ games)." + ("" if rs == season else f" {D.season_label(season)} is only a few games old."))
    pl = D.players()
    cols = st.columns(5)
    for c, r in zip(cols, b.head(5).itertuples()):
        photo = pl.photo.get(r.player)
        img = (f"<div style='width:64px;height:64px;border-radius:50%;margin:0 auto;background:url(\"{photo}\") top center/cover'></div>"
               if isinstance(photo, str) and photo.startswith("http") else
               f"<div style='width:64px;height:64px;margin:0 auto;display:flex;align-items:center;justify-content:center'>{logo(r.team.split('/')[-1], 48)}</div>")
        c.markdown(f"<div class='stat-card' style='text-align:center'>{img}<div style='font-weight:700;margin-top:6px'>{r.name}</div>"
                   f"<div class='stat-sub'>{logo(r.team.split('/')[-1], 14)} {r.team} · {D.POS_NAME[r.pos]}<br><b>{r.gar_g:+.2f} GAR/g</b>"
                   f"</div></div>", unsafe_allow_html=True)
    P.link_to("ratings", "Full player ratings")

if len(ps):
    P.section(f"{D.season_label(season)} leaders")
    gs = D.goalie_seasons()
    min_sf = int(min(100, 0.4 * gs[gs.season == season].sf.max())) if (gs.season == season).any() else 100
    gs = gs[(gs.season == season) & (gs.sf >= min_sf)]
    lead = [("Points", ps, "pts", "{:.0f}"), ("Goals", ps, "g", "{:.0f}"), ("Assists", ps, "a", "{:.0f}"),
            ("Loose balls", ps, "lb", "{:.0f}"), ("Caused turnovers", ps, "cto", "{:.0f}"), (f"Save % ({min_sf}+ shots)", gs, "sv_pct", "{:.3f}")]
    cols = st.columns(6)
    for c, (lab, df, col, fmt) in zip(cols, lead):
        top = df.sort_values(col, ascending=False).head(3)
        with c:
            P.leader_card(lab, [(r.team.split("/")[-1], r.name, fmt.format(getattr(r, col))) for r in top.itertuples()])
    P.link_to("leaderboards", "All leaderboards")

if len(sched):
    up = sched[(sched.season == season) & (sched.status != "COMP")].copy()
    up["start"] = pd.to_datetime(up.start_utc, utc=True, errors="coerce")
    up = up[up.start >= pd.Timestamp.now(tz="UTC")].sort_values("start").head(6)
    if len(up):
        P.section("Next up", "Open Matchup history for the head-to-head record.")
        cols = st.columns(3)
        for i, r in enumerate(up.itertuples()):
            when = r.start.tz_convert("America/New_York").strftime("%a %b %d · %I:%M %p ET").replace(" 0", " ")
            cols[i % 3].markdown(f"<div class='mini-card'><div class='mini-line'>{logo(r.away, 22)} <span>{TEAM_NAME.get(r.away, r.away)}</span></div>"
                                 f"<div class='mini-line'>{logo(r.home, 22)} <span>at {TEAM_NAME.get(r.home, r.home)}</span></div>"
                                 f"<div class='mini-line m'>{when} · {r.venue or ''}</div></div>", unsafe_allow_html=True)
        P.link_to("matchup", "Matchup history")

P.section("Find what you need")
DEST = [("How good is this player?", "players", "Player profiles", "Career, season and game log, ranked against his position."),
        ("Who are the best players overall?", "ratings", "Player ratings (GAR)", "One value scale for every position: goals added per game above replacement."),
        ("Who is good this season, and why?", "league", "League overview", "Standings, goal difference, shooting and goaltending, offence vs defence."),
        ("How good is this team?", "teams", "Team profiles", "Results, roster production, splits and history."),
        ("Who wins this matchup?", "matchup", "Matchup history", "Head-to-head results and the stat edges between two teams."),
        ("Who leads the league?", "leaderboards", "Leaderboards", "Every count and rate stat by season and position."),
        ("How did a game go?", "game", "Game Center", "Box score, scoring by quarter, scoring summary, penalties."),
        ("Goalies and faceoffs?", "specialists", "Goalies & specialists", "Save %, goals saved above average, faceoff men."),
        ("Player A or player B?", "compare_players", "Compare players", "Side by side on the same stats, with GAR.")]
cols = st.columns(3)
for i, (q, key, lab, body) in enumerate(DEST):
    with cols[i % 3]:
        P.nav_card(q, body)
        P.link_to(key, lab)
