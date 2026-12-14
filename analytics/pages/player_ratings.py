"""Player ratings: GAR (goals added per game above replacement), one scale for forwards, transition, defence and
goalies. A performance record, not a forecast: what each player's games were worth (analytics/ratings.py)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from analytics import ratings as R
from nll.brand import logo

P.init_page("Player ratings", "Goals added per game above a replacement player at the same position: one scale for "
            "forwards, transition, defence and goalies.", kicker="Players")
board, Pv, Gv = D.ratings()
COMP = R.COMPONENTS
seasons = sorted(board.season.unique(), reverse=True)
t_board, t_card, t_career, t_how = st.tabs(["Season board", "Player card", "Career", "How it works"])

CFG = {"GAR/g": st.column_config.NumberColumn(format="%+.2f", help="Goals added per game above replacement"),
       "GAR": st.column_config.NumberColumn(format="%+.1f", help="GAR/g × games"),
       "Value/g": st.column_config.NumberColumn(format="%+.2f", help="Value per game before replacement"),
       **{v: st.column_config.NumberColumn(format="%+.2f") for v in COMP.values()}}

def _cards(d: pd.DataFrame, sub) -> None:
    """Photo cards for the top of a board. One position picked: its top 4. Several: the best at each.
    `d` needs player, pos, name, team; `sub(row)` is the HTML line under the name."""
    if d.empty:
        return
    if d.pos.nunique() == 1:
        top = d.head(4).assign(label=[f"#{i} {D.POS_NAME[p_]}" for i, p_ in enumerate(d.head(4).pos, 1)])
    else:
        top = d.groupby("pos").head(1).set_index("pos").reindex([p for p in D.POS_NAME if p in set(d.pos)]).reset_index()
        top["label"] = "Best " + top.pos.map(D.POS_NAME).str.lower()
    pl = D.players()
    cols = st.columns(len(top))
    for col, (_, r) in zip(cols, top.iterrows()):
        ph = pl.photo.get(r.player)
        tm = str(r.team).split("/")[-1]
        img = (f"<div style='width:64px;height:64px;border-radius:50%;margin:6px auto;background:url(\"{ph}\") top center/cover'></div>"
               if isinstance(ph, str) and ph.startswith("http") else
               f"<div style='margin:6px auto;width:64px;display:flex;justify-content:center'>{logo(tm, 56)}</div>")
        col.markdown(f"<div class='stat-card' style='text-align:center'><div class='stat-label'>{r.label}</div>{img}"
                     f"<div style='font-weight:700'>{r['name']}</div><div class='stat-sub'>{sub(r)}</div></div>",
                     unsafe_allow_html=True)


with t_board:
    c = st.columns([1, 2.4, 1, 1.3])
    season = c[0].selectbox("Season", seasons, format_func=D.season_label, key="pr_season")
    pos = c[1].pills("Position", list(D.POS_NAME), selection_mode="multi", default=list(D.POS_NAME),
                     format_func=D.POS_NAME.get, key="pr_pos") or list(D.POS_NAME)
    tg = D.team_games()
    team_gp = tg[(tg.season == season) & ~tg.playoffs].groupby("team").game_id.nunique()
    auto = max(1, int(0.5 * team_gp.median())) if len(team_gp) else 8
    min_g = c[2].number_input("Min games", 1, 30, auto, key=f"pr_min_{season}", help="Defaults to half the games teams have played.")
    sort = c[3].radio("Sort by", ["GAR/g", "GAR"], horizontal=True, key="pr_sort")
    d = board[(board.season == season) & (board.gp >= min_g) & board.pos.isin(pos)].copy()
    d["pos_rank"] = d.groupby("pos").gar_g.rank(ascending=False, method="min").astype(int)
    d = d.sort_values("gar_g" if sort == "GAR/g" else "gar", ascending=False).reset_index(drop=True)
    d.insert(0, "Rank", range(1, len(d) + 1))
    _cards(d, lambda r: f"{logo(str(r.team).split('/')[-1], 14)} {r.team} · {r.gar_g:+.2f} GAR/g")
    out = d[["Rank", "pos_rank", "name", "team", "pos", "gp", "gar_g", "gar", "value_g"] + list(COMP)].rename(columns={
        "pos_rank": "Pos rank", "name": "Player", "team": "Team", "pos": "Pos", "gp": "GP", "gar_g": "GAR/g", "gar": "GAR",
        "value_g": "Value/g", **COMP})
    out = out.loc[:, (out != 0).any(axis=0) | ~out.columns.isin(list(COMP.values()))]
    out["_t"] = d.team
    ev = P.table(out, {**CFG, "_t": None}, height=560, logo_team="_t", on_select="rerun", selection_mode="single-row",
                 key=f"pr_tbl_{season}_{sort}")
    if ev and ev.selection and ev.selection.rows:
        pid = int(d.player.iloc[ev.selection.rows[0]])
        P.select("player", pid)
        P.link_to("players", f"Profile: {D.name_of(pid)}", player=pid)
    P.download(out, f"gar_{season}", key="pr_csv")
    st.caption(f"{len(d)} players with {min_g}+ games (goalies: starts). Each component is goals per game; GAR/g is their "
               "sum minus the position's replacement level (20th percentile of regulars over three seasons). Goalies get half "
               "the result of every shot on goal, shooters the other half, so no goal counts twice.")

with t_card:
    c = st.columns([1, 2.5])
    s2 = c[0].selectbox("Season", seasons, format_func=D.season_label, key="pr_card_season")
    pool = board[(board.season == s2) & (board.gp >= min(3, board[board.season == s2].gp.max()))].sort_values("gar_g", ascending=False)
    pre = P.selected("player")
    ids = list(pool.player)
    try:
        pre = int(pre) if pre is not None else None
    except ValueError:
        pre = None
    pid = c[1].selectbox("Player", ids, index=P.index_of(ids, pre), format_func=lambda p: f"{D.name_of(p)} ({pool.set_index('player').team.get(p, '')})",
                         key=f"pr_card_{s2}")
    r = pool.set_index("player").loc[pid]
    same = pool[pool.pos == r.pos]
    k = st.columns(4)
    with k[0]:
        P.stat_card("GAR / game", f"{r.gar_g:+.2f}", sub=f"#{int((same.gar_g > r.gar_g).sum()) + 1} of {len(same)} {D.POS_NAME[r.pos].lower()}s",
                    team=str(r.team).split("/")[-1])
    with k[1]:
        P.stat_card("GAR total", f"{r.gar:+.1f}", sub=f"{int(r.gp)} games")
    with k[2]:
        P.stat_card("Value / game", f"{r.value_g:+.2f}", sub=f"replacement {r.replacement:+.2f}")
    with k[3]:
        P.stat_card("Position average", f"{same.gar_g.mean():+.2f}", sub=D.POS_NAME[r.pos])
    comp = pd.DataFrame({"Component": list(COMP.values()), "Player": [r[c_] for c_ in COMP],
                         "Position average": [same[c_].mean() for c_ in COMP]})
    comp = comp[(comp.Player != 0) | (comp["Position average"] != 0)]
    long = comp.melt("Component", var_name="Who", value_name="Goals per game")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        y=alt.Y("Component:N", sort=list(comp.Component), title=None), x=alt.X("Goals per game:Q"),
        yOffset="Who:N", color=alt.Color("Who:N", scale=alt.Scale(range=["#2a78d6", "#c9c8c2"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Component", "Who", alt.Tooltip("Goals per game:Q", format="+.3f")]).properties(height=36 * len(comp) + 40), width="stretch")
    hist = board[board.player == pid].sort_values("season")
    if len(hist) > 1:
        st.markdown("##### By season")
        st.dataframe(pd.DataFrame({"Season": hist.season.map(D.season_label), "Team": hist.team, "GP": hist.gp, "GAR/g": hist.gar_g,
                                   "GAR": hist.gar}).iloc[::-1], hide_index=True, width="stretch", column_config=CFG)
    P.link_to("players", "Full profile", player=int(pid))

with t_career:
    car = R.career_board(board)
    c = st.columns([2.4, 1, 1])
    pos = c[0].pills("Position", list(D.POS_NAME), selection_mode="multi", default=list(D.POS_NAME), format_func=D.POS_NAME.get,
                     key="pr_car_pos") or list(D.POS_NAME)
    mg = c[1].number_input("Min games", 1, 500, 80, key="pr_car_min")
    srt = c[2].radio("Sort by", ["GAR", "GAR/g"], horizontal=True, key="pr_car_sort")
    x = car[(car.gp >= mg) & car.pos.isin(pos)].sort_values("gar" if srt == "GAR" else "gar_g", ascending=False).head(200)
    x["name"] = x.player.map(D.names())
    x["team"] = x.player.map(board.sort_values("season").groupby("player").team.last()).fillna("")
    _cards(x, lambda r: f"{int(r.gp)} games · {r.gar:+.1f} GAR · {r.gar_g:+.2f}/g")
    car_out = pd.DataFrame({"Player": x.name, "Pos": x.pos, "Seasons": x.seasons,
                            "Span": x["first"].map(D.season_label) + " to " + x["last"].map(D.season_label),
                            "GP": x.gp, "GAR": x.gar, "GAR/g": x.gar_g})
    st.dataframe(car_out, hide_index=True, width="stretch", height=560, column_config=CFG)
    P.download(car_out, "gar_career", key="pr_car_csv")
    st.caption("Career since 2005-06 (the first season with full player game lines). Each season measured against its own "
               "replacement level.")

with t_how:
    st.markdown(f"""
**GAR = goals added per game above a replacement player at the same position.** It values every box-score event in
goals, so a forward, a transition player, a defender and a goalie sit on one scale. It describes what happened (no
shrinkage); small samples swing, so check games played.

| Component | How it is valued |
|---|---|
| **Shot volume** | every shot on goal earns the league's goals per shot on goal (its expected goals) minus {R.SHOT_COST:.0%} of a possession's value (the possession it uses up) |
| **Finishing** | goals minus expected goals; the shooter keeps {R.SHOOTER_SHARE:.0%}, the goalie who faced it the rest |
| **Assists** | an assisted goal hands {R.ASSIST_A1:.2f} (first assist) and {R.ASSIST_A2:.2f} (second) of its value to the passers, taken out of the scorer's credit |
| **Loose balls, caused turnovers, turnovers** | the value of a possession (league goals ÷ ~{R.POSS_PER_TEAM_GAME:.0f} possessions per team-game) × the share each event is measured to be worth on the scoreboard ({R.LB_SHARE:.2f}, {R.CTO_SHARE:.2f}, {R.TO_SHARE:.2f}) |
| **Blocks** | {R.BLK_VALUE:.2f} goals per blocked shot (recorded from 2021-22) |
| **Faceoffs** | net wins × {R.FO_SHARE:.2f} of a possession: across a game a faceoff edge barely moves the score |
| **Penalties** | penalty minutes × the league's net power-play goals per penalty minute |
| **Saves** | goalies: half of goals saved above a league-average save % on the shots faced |
| **Team defence** | {R.SAVE_DEF_SHARE:.0%} of the goalie's half goes to the defence and transition players who dressed, shared equally |

**Replacement level**: the 20th percentile of regulars ({R.MIN_GAMES_REG}+ games) at the position, pooled over the season and
the two before it (steadier for goalies). Goalies are rated per start (30+ minutes).

**Checks** (2016-2026, `research/analytics_rating_check.py`):
- Team GAR difference tracks the real goal margin game by game: slope 0.90, correlation 0.96.
- It repeats: odd vs even games within a season r 0.90; season to season r 0.80 for runners (goalies 0.27, like save %).
- The possession weights are measured, not chosen: game margin regressed on team loose balls, caused turnovers,
  turnovers, faceoffs and penalties gives about 0.06 goals per loose ball and caused turnover, almost nothing for
  turnovers and faceoff wins once the rest is known.

**What it can't see**: off-ball defence, screens and picks, transition carries that don't end in a stat, time on the floor.
Defenders are judged on loose balls, caused turnovers, blocks, penalties and their share of team saves, so pure stoppers
rate lower than their coaches would rate them.
""")
