"""Assist network: who sets up whom, from the timed goal log (scorer, first and second assist), 2005-06 on."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import TEAM_NAME

P.init_page("Assist network", "Who sets up whom: passer → scorer connections from every goal's credited assists.", kicker="Players")
gl = D.lake("goals")
g = D.games()
gl = gl.merge(g[["game_id", "season", "playoffs"]], on="game_id")
season = P.season_picker(key="an_season")
team = P.team_picker(season, key=f"an_team_{season}")
po = P.scope_picker(key="an_scope")
which = st.segmented_control("Assists counted", ["First assist", "Both assists"], default="First assist", key="an_which") or "First assist"
x = gl[(gl.season == season) & (gl.team == team) & (gl.playoffs == po)]
if x.empty:
    st.info("No goals for that selection.")
    st.stop()
nm = D.names()
lg = gl[(gl.season == season) & (gl.playoffs == po)]
k = st.columns(4)
k[0].metric("Goals", len(x))
k[1].metric("Assisted", f"{x.a1.notna().mean():.0%}", f"league {lg.a1.notna().mean():.0%}", delta_color="off")
links = pd.concat([x[["scorer", "a1"]].rename(columns={"a1": "passer"}).assign(kind="A1")]
                  + ([x[["scorer", "a2"]].rename(columns={"a2": "passer"}).assign(kind="A2")] if which == "Both assists" else []))
links = links.dropna(subset=["passer"])
links["passer"] = links.passer.astype("int64")
fed = links.groupby("passer").size().sort_values(ascending=False)
k[2].metric("Top-2 passers' share", f"{fed.head(2).sum() / max(fed.sum(), 1):.0%}")
sc = x.groupby("scorer").size().sort_values(ascending=False)
k[3].metric("Different scorers", int(sc.size), f"top scorer {sc.iat[0] / len(x):.0%} of goals", delta_color="off")

pairs = links.groupby(["passer", "scorer"]).size().rename("Goals").reset_index()
pairs["Passer"] = pairs.passer.map(nm)
pairs["Scorer"] = pairs.scorer.map(nm)
l, r = P.ui.flow([1.35, 1], 420, gap="large", key="an_top")
with l:
    st.markdown("##### Passer → scorer")
    tp = fed.head(10).index.map(nm).tolist()
    ts = sc.head(12).index.map(nm).tolist()
    hm = pairs[pairs.Passer.isin(tp) & pairs.Scorer.isin(ts)]
    st.altair_chart((alt.Chart(hm).mark_rect().encode(
        x=alt.X("Scorer:N", sort=ts, title="Scorer", axis=alt.Axis(labelAngle=-40)), y=alt.Y("Passer:N", sort=tp, title="Passer"),
        color=alt.Color("Goals:Q", scale=alt.Scale(scheme="blues"), legend=None), tooltip=["Passer", "Scorer", "Goals"])
        + alt.Chart(hm).mark_text(fontSize=12).encode(x=alt.X("Scorer:N", sort=ts), y=alt.Y("Passer:N", sort=tp), text="Goals:Q"))
        .properties(height=380), width="stretch")
with r:
    st.markdown("##### Top connections")
    st.dataframe(pairs.sort_values("Goals", ascending=False)[["Passer", "Scorer", "Goals"]].head(15), hide_index=True,
                 width="stretch", height=380)
    P.download(pairs.sort_values("Goals", ascending=False)[["Passer", "Scorer", "Goals"]], f"assist_pairs_{team}_{season}", key="an_csv_pairs")

st.markdown("##### Creation profile")
prof = pd.DataFrame({"Goals": sc, "Unassisted": x[x.a1.isna()].groupby("scorer").size(),
                     "Assists": fed, "PP goals": x[x.pp].groupby("scorer").size()}).fillna(0).astype(int)
prof["Player"] = prof.index.map(nm)
prof["Assisted %"] = 1 - prof.Unassisted / prof.Goals.where(prof.Goals > 0)
prof["Top target"] = [pairs[pairs.passer == p].sort_values("Goals").Scorer.iloc[-1] if (pairs.passer == p).any() else "" for p in prof.index]
prof["Top feeder"] = [pairs[pairs.scorer == p].sort_values("Goals").Passer.iloc[-1] if (pairs.scorer == p).any() else "" for p in prof.index]
prof = prof.sort_values(["Goals", "Assists"], ascending=False)
st.dataframe(prof[["Player", "Goals", "Unassisted", "Assisted %", "Assists", "PP goals", "Top target", "Top feeder"]], hide_index=True,
             width="stretch", column_config={"Assisted %": P.PCT})
P.download(prof[["Player", "Goals", "Unassisted", "Assisted %", "Assists", "PP goals", "Top target", "Top feeder"]], f"creation_{team}_{season}", key="an_csv_prof")
st.caption("From the timed goal log. Unassisted = no credited assist. 'Assists' counts the assist type chosen above.")

st.markdown("##### League: share of goals assisted, by team")
by = lg.groupby("team").agg(n=("a1", "size"), a=("a1", lambda s: s.notna().mean()), a2=("a2", lambda s: s.notna().mean())).reset_index()
by["name"] = by.team.map(lambda t: TEAM_NAME.get(t, t))
st.altair_chart(alt.Chart(by).mark_bar().encode(
    y=alt.Y("name:N", sort="-x", title=None), x=alt.X("a:Q", title="Goals with an assist", axis=alt.Axis(format="%")),
    color=alt.condition(alt.datum.team == team, alt.value(D.color(team)), alt.value("#c9c8c2")),
    tooltip=["name", alt.Tooltip("a:Q", format=".1%"), alt.Tooltip("a2:Q", format=".1%", title="with two assists")])
    .properties(height=26 * len(by) + 30), width="stretch")
