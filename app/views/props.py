import pandas as pd
import streamlit as st

from common import american, game_live, has_overrides, header, lake, pct

header("Player Props", "Balanced TRUE odds for every dressed player (no margin). Lines oX.5 = player records X+1 or more. "
       "Team goals come from the game model and are split over the lineup, so props agree with the game lines.")

pg = lake("proj_games").sort_values(["date", "start_utc"])
props = lake("proj_props")
if not len(props):
    st.info("No projections yet.")
    st.stop()
pg["label"] = [f"{pd.Timestamp(d):%a %b %d} · {a} @ {h}" for d, a, h in zip(pg.date, pg.away, pg.home)]
STAT = {"Points": "pts", "Goals": "g", "Assists": "a", "Shots on goal": "sog", "Loose balls": "lb", "Goalie saves": "saves"}

c1, c2, c3 = st.columns([2, 1, 1])
games = c1.multiselect("Games", pg.label.tolist(), default=pg.label.tolist()[:6])
stat = c2.selectbox("Stat", list(STAT))
pos = c3.multiselect("Position", ["F", "T", "D"], default=["F", "T"]) if stat != "Goalie saves" else ["G"]
ids = pg[pg.label.isin(games)].nll_id
p = props[props.nll_id.isin(ids)].copy()
if has_overrides():
    parts = []
    for r in pg[pg.label.isin(games)].itertuples():
        parts.append(game_live(r.home, r.away)["props"].assign(nll_id=r.nll_id))
    p = pd.concat(parts, ignore_index=True)
    st.caption("🎛️ Overrides active: props re-simulated.")
s = STAT[stat]
p = p[p.pos.isin(pos)]
lines = sorted([c for c in p.columns if c.startswith(f"{s}_o")], key=lambda c: float(c.split("_o")[1]))
show_odds = st.toggle("Show American odds (instead of probabilities)", value=False)
mean_col = f"{s}_mean"
p = p.sort_values(mean_col, ascending=False)
out = pd.DataFrame({"Player": p["name"], "Team": p.team, "Opp": p.opp, "Pos": p.pos, "Proj": p[mean_col].round(2)})
for c in lines:
    v = p[c]
    out[f"o{c.split('_o')[1]}"] = v.map(american) if show_odds else v.map(pct)
st.dataframe(out.dropna(subset=["Proj"]), hide_index=True, width="stretch", height=700)
st.caption("Probabilities come from 20,000 simulations per game. A player's share of his team's goals, assists and shots "
           "is his rating to the power 1.15 (fitted so star tails match history: top-10% 4+ goals 26.4% projected vs 25.2% actual).")
