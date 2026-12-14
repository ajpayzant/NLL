"""Compare players: two to six players side by side over a season, a career or the last 5 / 10 games, with GAR,
a visual comparison and career arcs."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import logo

P.init_page("Compare players", "Two to six players on the same stats, over a season, a career or recent form, with GAR.",
            kicker="Players")
season = P.season_picker(key="cp_season_sb")
po = P.scope_picker(key="cp_scope_sb")
board, _, _ = D.ratings()
c = st.columns([2.2, 3])
scope = P.window_picker("cp_window", container=c[0], label="Comparison context")
pool = D.player_scope(po, scope, season)
if pool.empty:
    st.info(f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}.")
    st.stop()
pool = pool.sort_values("pts", ascending=False)
ids = list(pool.player)
pre = P.selected("player")
try:
    pre = int(pre) if pre is not None else None
except ValueError:
    pre = None
default = ([pre] if pre in ids else []) + [p for p in ids[:2] if p != pre]
picked = c[1].multiselect("Players (2-6)", ids, default=default[:2], max_selections=6,
                          format_func=lambda p: f"{D.name_of(p)} · {pool.set_index('player').team.get(p, '')}",
                          key=f"cp_players_{scope}_{season}_{po}")
if len(picked) < 2:
    st.info("Pick at least two players.")
    st.stop()
span = D.scope_label(scope, season) + (" · playoffs" if po else "")
L = pool.set_index("player")
pl = D.players()
if scope == "Career":
    from analytics import ratings as R
    B = R.career_board(board).set_index("player")
else:
    B = board[board.season == season].set_index("player")
cols = P.ui.flow(min(len(picked), 3), 240, key="cp_cards")
for i, p in enumerate(picked):
    r = L.loc[p]
    ph = pl.photo.get(p)
    tm = str(r.team).split("/")[-1]
    img = (f"<div style='width:72px;height:72px;border-radius:50%;margin:0 auto;background:url(\"{ph}\") top center/cover'></div>"
           if isinstance(ph, str) and ph.startswith("http") else f"<div style='display:flex;justify-content:center'>{logo(tm, 64)}</div>")
    gar = B.gar_g.get(p)
    cols[i % len(cols)].markdown(
        f"<div class='stat-card' style='text-align:center'>{img}<div style='font-weight:700;margin-top:6px'>{D.name_of(p)}</div>"
        f"<div class='stat-sub'>{logo(tm, 14)} {r.team} · {D.POS_NAME.get(r.pos, r.pos)} · {int(r.gp)} games<br>"
        + (f"<b>{gar:+.2f} GAR/g</b>" if pd.notna(gar) and scope in ("Season", "Career") else "") + "</div></div>",
        unsafe_allow_html=True)
SPEC = [("Games", "gp", "{:.0f}", False), ("Points", "pts", "{:.0f}", False), ("Goals", "g", "{:.0f}", False),
        ("Assists", "a", "{:.0f}", False), ("Points / game", "pts_g", "{:.2f}", False), ("Goals / game", "g_g", "{:.2f}", False),
        ("Assists / game", "a_g", "{:.2f}", False), ("Shots on goal / game", "sog_g", "{:.2f}", False),
        ("Shooting %", "sh_pct", "{:.1%}", False), ("Loose balls / game", "lb_g", "{:.2f}", False),
        ("Caused TOs / game", "cto_g", "{:.2f}", False), ("Turnovers / game", "to_g", "{:.2f}", True),
        ("Blocked shots / game", "blk_g", "{:.2f}", False), ("PIM / game", "pim_g", "{:.2f}", True),
        ("Power-play goals", "ppg", "{:.0f}", False), ("Faceoff %", "fo_pct", "{:.1%}", False),
        ("Faceoffs taken / game", "fo_g", "{:.1f}", False)]
rows = []
for n, col, f, low in SPEC:
    v = L.loc[picked, col]
    if v.isna().all() or (col == "fo_g" and (v.fillna(0) == 0).all()):
        continue
    best = v.idxmin() if low else v.idxmax()
    rows.append({"Stat": n, **{D.name_of(p): ("★ " if p == best and n != "Games" else "") + (f.format(v[p]) if pd.notna(v[p]) else "—")
                               for p in picked}})
if scope in ("Season", "Career"):
    g = B.gar_g.reindex(picked)
    gbest = g.idxmax() if g.notna().any() else None
    rows.append({"Stat": "GAR / game", **{D.name_of(p): ("★ " if p == gbest else "") + (f"{g[p]:+.2f}" if pd.notna(g[p]) else "—")
                                          for p in picked}})
P.section("Comparison matrix", f"{span}. ★ = best of the players compared (fewer is better for turnovers and PIM).")
mat = pd.DataFrame(rows)
st.dataframe(mat, hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3)
P.download(mat, f"compare_players_{scope}_{season}", key="cp_csv")
if scope.startswith("Last"):
    st.caption("GAR is a full-season rating, so it is left out of the last-games view.")

P.section("Visual comparison", "Any stat; percentile is against every runner at the same position in the same span "
          "with at least half the games of the busiest.")
VIS = {n: (c_, low, f) for n, c_, f, low in SPEC if c_ != "gp" and L.loc[picked, c_].notna().any()}
vm = st.selectbox("Stat", list(VIS), key="cp_vis")
vc, vlow, vf = VIS[vm]
vd = L.loc[picked].reset_index()
vd["Player"] = vd.player.map(D.names())
fmt = ".1%" if "%" in vf else (".2f" if "2f" in vf else ".0f")
st.altair_chart(alt.Chart(vd).mark_bar(cornerRadiusEnd=3, color="#2a78d6").encode(
    y=alt.Y("Player:N", sort=[D.name_of(p) for p in picked], title=None),
    x=alt.X(f"{vc}:Q", title=vm + (" (fewer is better)" if vlow else ""), axis=alt.Axis(format=fmt)),
    tooltip=["Player", "team", alt.Tooltip(f"{vc}:Q", format=fmt)]).properties(height=40 * len(picked) + 40), width="stretch")
prof = []
for n, (c_, low, f) in VIS.items():
    if c_ in ("pts", "g", "a", "ppg"):
        continue
    for p in picked:
        me = L.loc[p]
        peers = pool[(pool.pos == me.pos) & (pool.gp >= max(1, pool[pool.pos == me.pos].gp.max() * .5))][c_].dropna()
        if len(peers) < 5 or pd.isna(me[c_]):
            continue
        pct = ((peers > me[c_]).mean() if low else (peers < me[c_]).mean()) * 100
        prof.append({"Stat": n, "Player": D.name_of(p), "Percentile": round(pct)})
if prof:
    st.altair_chart(alt.Chart(pd.DataFrame(prof)).mark_circle(size=130, opacity=.9).encode(
        y=alt.Y("Stat:N", sort=[n for n in VIS], title=None),
        x=alt.X("Percentile:Q", scale=alt.Scale(domain=[0, 100]), title="Percentile at his position (100 = best)"),
        color=alt.Color("Player:N", sort=[D.name_of(p) for p in picked], legend=alt.Legend(orient="top", title=None)),
        tooltip=["Player", "Stat", "Percentile"]).properties(height=28 * len({x['Stat'] for x in prof}) + 40), width="stretch")

P.section("Career arc", "By season, chosen game type.")
STAT = {"Points / game": "pts_g", "Goals / game": "g_g", "Assists / game": "a_g", "Loose balls / game": "lb_g",
        "Caused TOs / game": "cto_g", "GAR / game": "gar_g"}
s = st.segmented_control("Arc stat", list(STAT), default="Points / game", key="cp_stat") or "Points / game"
ps_all = D.player_seasons(po)
d = ps_all[ps_all.player.isin(picked)].merge(board[["season", "player", "gar_g"]], on=["season", "player"], how="left")
d["Player"] = d.player.map(D.names())
d["label"] = d.season.map(D.season_label)
st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
    x=alt.X("season:O", title=None, axis=alt.Axis(labelExpr="(datum.value-1) + '-' + slice(datum.value+'', 2)")),
    y=alt.Y(f"{STAT[s]}:Q", title=s), color=alt.Color("Player:N", legend=alt.Legend(orient="top", title=None)),
    tooltip=["Player", "label", "gp", alt.Tooltip(f"{STAT[s]}:Q", format=".2f")]).properties(height=320), width="stretch")
st.caption("Goalies are compared on Goalies & specialists.")
