"""Compare players: two to four players side by side on the same stats (season or career), with GAR and a chart."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import logo

P.init_page("Compare players", "Two to four players on the same stats, season or career, with GAR.", kicker="Players")
ps_all = D.player_seasons()
board, _, _ = D.ratings()
cur = D.latest_completed_season()
c = st.columns([1.2, 1.4, 3.4])
mode = c[0].segmented_control("Span", ["Season", "Career"], default="Season", key="cp_mode") or "Season"
if mode == "Season":
    season = c[1].selectbox("Season", D.seasons(), format_func=D.season_label, key="cp_season")
    pool = ps_all[ps_all.season == season]
else:
    season = None
    c[1].markdown("&nbsp;")
    sums = ["gp", "g", "a", "pts", "sog", "lb", "to", "cto", "blk", "pim", "ppg", "fow", "foa"]
    pool = ps_all.groupby("player").agg(**{k: (k, "sum") for k in sums}, pos=("pos", lambda s: s.mode().iat[0]),
                                        team=("team", "last"), name=("name", "first"), last=("season", "max")).reset_index()
    for k in ["g", "a", "pts", "sog", "lb", "to", "cto", "pim"]:
        pool[f"{k}_g"] = pool[k] / pool.gp
    pool["sh_pct"] = pool.g / pool.sog.where(pool.sog > 0)
    pool["fo_pct"] = pool.fow / pool.foa.where(pool.foa > 0)
pool = pool.sort_values("pts", ascending=False)
ids = list(pool.player)
pre = P.selected("player")
try:
    pre = int(pre) if pre is not None else None
except ValueError:
    pre = None
default = ([pre] if pre in ids else []) + [p for p in ids[:2] if p != pre]
picked = c[2].multiselect("Players", ids, default=default[:2], max_selections=4, format_func=lambda p: f"{D.name_of(p)}",
                          key=f"cp_players_{mode}_{season}")
if len(picked) < 2:
    st.info("Pick at least two players.")
    st.stop()
L = pool.set_index("player")
pl = D.players()
cols = st.columns(len(picked))
if mode == "Season":
    B = board[board.season == season].set_index("player")
else:
    from analytics import ratings as R
    B = R.career_board(board).set_index("player")
for cc, p in zip(cols, picked):
    r = L.loc[p]
    ph = pl.photo.get(p)
    tm = str(r.team).split("/")[-1]
    img = (f"<div style='width:72px;height:72px;border-radius:50%;margin:0 auto;background:url(\"{ph}\") top center/cover'></div>"
           if isinstance(ph, str) and ph.startswith("http") else f"<div style='display:flex;justify-content:center'>{logo(tm, 64)}</div>")
    gar = B.gar_g.get(p)
    cc.markdown(f"<div class='stat-card' style='text-align:center'>{img}<div style='font-weight:700;margin-top:6px'>{D.name_of(p)}</div>"
                f"<div class='stat-sub'>{logo(tm, 14)} {r.team} · {D.POS_NAME.get(r.pos, r.pos)}<br>"
                + (f"<b>{gar:+.2f} GAR/g</b>" if pd.notna(gar) else "") + "</div></div>", unsafe_allow_html=True)
SPEC = [("Games", "gp", "{:.0f}", False), ("Points", "pts", "{:.0f}", False), ("Goals", "g", "{:.0f}", False),
        ("Assists", "a", "{:.0f}", False), ("Points / game", "pts_g", "{:.2f}", False), ("Goals / game", "g_g", "{:.2f}", False),
        ("Assists / game", "a_g", "{:.2f}", False), ("Shots on goal / game", "sog_g", "{:.2f}", False),
        ("Shooting %", "sh_pct", "{:.1%}", False), ("Loose balls / game", "lb_g", "{:.2f}", False),
        ("Caused TOs / game", "cto_g", "{:.2f}", False), ("Turnovers / game", "to_g", "{:.2f}", True),
        ("PIM / game", "pim_g", "{:.2f}", True), ("Power-play goals", "ppg", "{:.0f}", False), ("Faceoff %", "fo_pct", "{:.1%}", False)]
rows = []
for n, col, f, low in SPEC:
    v = L.loc[picked, col]
    if v.isna().all():
        continue
    best = v.idxmin() if low else v.idxmax()
    rows.append({"Stat": n, **{D.name_of(p): ("★ " if p == best and n != "Games" else "") + (f.format(v[p]) if pd.notna(v[p]) else "—")
                               for p in picked}})
g = B.gar_g.reindex(picked)
gbest = g.idxmax() if g.notna().any() else None
rows.append({"Stat": "GAR / game", **{D.name_of(p): ("★ " if p == gbest else "") + (f"{g[p]:+.2f}" if pd.notna(g[p]) else "—")
                                      for p in picked}})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3)
st.caption("★ = best of the players compared (fewer is better for turnovers and PIM).")

P.section("Career arc", "Points per game by season.")
STAT = {"Points / game": "pts_g", "Goals / game": "g_g", "Assists / game": "a_g", "Loose balls / game": "lb_g",
        "Caused TOs / game": "cto_g", "GAR / game": "gar_g"}
s = st.segmented_control("Stat", list(STAT), default="Points / game", key="cp_stat") or "Points / game"
d = ps_all[ps_all.player.isin(picked)].merge(board[["season", "player", "gar_g"]], on=["season", "player"], how="left")
d["Player"] = d.player.map(D.names())
d["label"] = d.season.map(D.season_label)
st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
    x=alt.X("season:O", title=None, axis=alt.Axis(labelExpr="(datum.value-1) + '-' + slice(datum.value+'', 2)")),
    y=alt.Y(f"{STAT[s]}:Q", title=s), color=alt.Color("Player:N", legend=alt.Legend(orient="top", title=None)),
    tooltip=["Player", "label", "gp", alt.Tooltip(f"{STAT[s]}:Q", format=".2f")]).properties(height=320), width="stretch")
