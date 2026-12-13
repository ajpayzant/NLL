import json

import numpy as np
import pandas as pd
import streamlit as st

from common import (COLOR, POS_NAME, american, badge, game_live, has_overrides, header, lake, pct, tables, team_label, ctx)

header("Game Center", "Upcoming NLL games: win probability, spread, total and team totals as balanced TRUE odds (no margin). "
       "Regulation ties go to sudden-death overtime.")

pg = lake("proj_games")
if not len(pg):
    st.info("No projections yet. Run `python -m nll.refresh`.")
    st.stop()
pg = pg.sort_values(["date", "start_utc"])
pg["label"] = [f"{pd.Timestamp(d):%a %b %d} · {a} @ {h}" for d, a, h in zip(pg.date, pg.away, pg.home)]
live = has_overrides()
if live:
    st.caption("🎛️ Your overrides are active: the selected game is re-simulated with them.")

c1, c2 = st.columns([3, 1])
sel = c1.selectbox("Game", pg.label.tolist())
view = c2.radio("Show", ["Selected game", "All games"], horizontal=True, label_visibility="collapsed")

if view == "All games":
    t = pg.copy()
    t["Game"] = t.away + " @ " + t.home
    t["Date"] = pd.to_datetime(t.date).dt.strftime("%a %b %d")
    tab = pd.DataFrame({"Date": t.Date, "Game": t.Game,
                        "Away xG": t.xg_away.round(1), "Home xG": t.xg_home.round(1),
                        "Home win": t.p_home.map(pct), "Home ML": t.p_home.map(american), "Away ML": t.p_away.map(american),
                        "Proj total": t.exp_total.round(1), "Proj margin (home)": t.exp_margin.round(1), "OT": t.p_ot.map(pct)})
    st.dataframe(tab, hide_index=True, width="stretch")
    st.stop()

row = pg[pg.label == sel].iloc[0]
if live:
    g = game_live(row.home, row.away)
    S = g["summary"]
    md, td = S["margin_dist"], S["total_dist"]
    props = g["props"]
    lus = g["lineups"]
else:
    S = row.to_dict()
    md = {int(k): v for k, v in json.loads(row.margin_dist).items()}
    td = {int(k): v for k, v in json.loads(row.total_dist).items()}
    props = lake("proj_props")
    props = props[props.nll_id == row.nll_id]
    lus = None

h, a = row.home, row.away
ph = S["p_home"]
st.markdown(f"""
<div class='card'>
 <div class='match'>
  <div class='team'>{badge(a)} {team_label(a)}</div>
  <div class='score'>{S['xg_away']:.1f} – {S['xg_home']:.1f}<small>EXPECTED GOALS</small></div>
  <div class='team'>{team_label(h)} {badge(h)}</div>
 </div>
 <div class='bar'><div style='width:{100*(1-ph):.1f}%;background:{COLOR.get(a,'#888')}'></div><div style='width:{100*ph:.1f}%;background:{COLOR.get(h,'#555')}'></div></div>
 <div class='barlbl'><span>{a} {pct(1-ph)} ({american(1-ph)})</span><span>OT {pct(S['p_ot'])}</span><span>{h} {pct(ph)} ({american(ph)})</span></div>
 <div class='kpis'>
  <div class='kpi'><div class='l'>Projected total</div><div class='v'>{S['exp_total']:.1f}</div></div>
  <div class='kpi'><div class='l'>Home margin</div><div class='v'>{S['exp_margin']:+.1f}</div></div>
  <div class='kpi'><div class='l'>{h} regulation win</div><div class='v'>{pct(S['p_home_reg'])}</div></div>
  <div class='kpi'><div class='l'>{a} regulation win</div><div class='v'>{pct(S['p_away_reg'])}</div></div>
  <div class='kpi'><div class='l'>Goes to OT</div><div class='v'>{pct(S['p_ot'])}</div></div>
 </div>
</div>""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Spread (full game)")
    rows = []
    for L in [-4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5]:
        p = sum(v for k, v in md.items() if k + L > 0)       # home covers home L
        rows.append({"Home line": f"{h} {L:+g}", "Home covers": pct(p), "Home odds": american(p), "Away odds": american(1 - p)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with c2:
    st.subheader("Total (full game)")
    c = S["exp_total"]
    rows = []
    for L in np.arange(np.floor(c) - 3.5, np.floor(c) + 4.5, 1.0):
        p = sum(v for k, v in td.items() if k > L)
        rows.append({"Line": f"o{L:g}", "Over": pct(p), "Over odds": american(p), "Under odds": american(1 - p)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with c3:
    st.subheader("Team totals (regulation)")
    from scipy.stats import poisson
    rows = []
    for t, mu in [(a, S["xg_away"]), (h, S["xg_home"])]:
        for L in np.arange(np.floor(mu) - 1.5, np.floor(mu) + 2.5, 1.0):
            p = poisson.sf(np.floor(L), mu)
            rows.append({"Team": t, "Line": f"o{L:g}", "Over": pct(p), "Over odds": american(p), "Under odds": american(1 - p)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("Projected lineups & key players")
cols = st.columns(2)
for col, t in zip(cols, [a, h]):
    with col:
        pp = props[(props.team == t)]
        sk = pp[pp.pos != "G"].sort_values("pts_mean", ascending=False)
        gk = pp[pp.pos == "G"]
        if len(gk):
            gr = gk.iloc[0]
            st.markdown(f"**{team_label(t)}** · goalie **{gr['name']}** (save% rating {gr['sv_pct']:.3f}, proj saves {gr['saves_mean']:.1f})")
        tab = pd.DataFrame({"Player": sk["name"], "Pos": sk.pos, "Goals": sk.g_mean.round(2), "Assists": sk.a_mean.round(2),
                            "Points": sk.pts_mean.round(2), "Shots": sk.sog_mean.round(1), "LB": sk.lb_mean.round(1)})
        st.dataframe(tab, hide_index=True, width="stretch", height=420)
inj = tables()["injuries"]
li = None
try:
    from nll.lineups import latest_injuries
    li = latest_injuries(inj, pd.Timestamp(row.date))
    li = li[li.team.isin([h, a])]
except Exception:
    pass
if li is not None and len(li):
    with st.expander(f"Official NLL injury report ({li.title.iloc[0]})"):
        st.dataframe(li[["team", "player", "status"]].rename(columns=str.title), hide_index=True)
        st.caption("Out and Doubtful players are removed from the projected lineup; Questionable players stay in. "
                   "Change this on Lineups & Overrides.")
