import json

import pandas as pd
import streamlit as st

from common import POS_NAME, ctx, header, lake, overrides, tables, team_label
from nll import lineups as LU

header("Lineups & Overrides", "Projected lineup per team = last game's dressed lineup, minus players listed Out/Doubtful on "
       "the official NLL injury report, refilled from the current roster. Override anything here: changes apply to "
       "every page for your session (download them to keep).")

T = tables()
c = ctx()
ov = overrides()
teams = sorted(T["rosters"].team.dropna().unique())
team = st.selectbox("Team", teams, format_func=team_label)
tov = ov.setdefault("teams", {}).setdefault(team, {})
lu = LU.project_lineup(team, c.asof, T["player_games"], T["goalie_games"], T["rosters"], c.RR, c.GR, T["injuries"], tov)

ro = T["rosters"][T["rosters"].team == team].copy()
ro["pos"] = ro.pos.fillna(ro.player.map(c.pos))
r = c.runner_table([p for p in ro.player if ro.set_index("player").pos.get(p) != "G"])
st.markdown(f"Last game: **{pd.Timestamp(lu['last_date']):%b %d}**" if lu["last_date"] is not None else "No games yet")
if lu["injuries"]:
    st.caption("Injury report: " + "; ".join(f"{i['player']} ({i['status']})" for i in lu["injuries"]))

tab = pd.DataFrame({"Dressed": [p in lu["runners"] for p in r.index], "Player": r["name"], "Pos": r.pos,
                    "Shots/G": r.sog.round(2), "Shooting %": (100 * r.shp).round(1), "Assists/G": r.a.round(2),
                    "LB/G": r.lb.round(2), "Proj pts/G": r.pts.round(2), "Games (4 yrs)": r.gp.fillna(0).astype(int)},
                   index=r.index)
pov = ov.setdefault("players", {})
for pid in tab.index:
    d = pov.get(str(pid), {})
    if "sog" in d: tab.loc[pid, "Shots/G"] = d["sog"]
    if "shp" in d: tab.loc[pid, "Shooting %"] = 100 * d["shp"]
    if "a" in d: tab.loc[pid, "Assists/G"] = d["a"]
tab = tab.sort_values(["Dressed", "Proj pts/G"], ascending=False)
st.subheader("Runners")
st.caption("Tick/untick **Dressed** to scratch or add players. Edit Shots/G, Shooting % or Assists/G (real units, the model's "
           "inputs); points update from them. A typical lineup dresses 16-17 runners.")
ed = st.data_editor(tab, key=f"ed_{team}", hide_index=True, width="stretch", height=640,
                    disabled=["Player", "Pos", "LB/G", "Proj pts/G", "Games (4 yrs)"],
                    column_config={"Shooting %": st.column_config.NumberColumn(format="%.1f", min_value=0.0, max_value=60.0),
                                   "Shots/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=20.0),
                                   "Assists/G": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=8.0)})
base_dressed = set(LU.project_lineup(team, c.asof, T["player_games"], T["goalie_games"], T["rosters"], c.RR, c.GR, T["injuries"], {})["runners"])
ed.index = tab.index
dressed = set(ed.index[ed.Dressed])
tov["scratch"] = sorted(int(p) for p in base_dressed - dressed)
tov["add"] = sorted(int(p) for p in dressed - base_dressed)
for pid in ed.index:
    d = {}
    if abs(ed.loc[pid, "Shots/G"] - round(r.sog[pid], 2)) > 1e-6: d["sog"] = float(ed.loc[pid, "Shots/G"])
    if abs(ed.loc[pid, "Shooting %"] - round(100 * r.shp[pid], 1)) > 1e-6: d["shp"] = float(ed.loc[pid, "Shooting %"]) / 100
    if abs(ed.loc[pid, "Assists/G"] - round(r.a[pid], 2)) > 1e-6: d["a"] = float(ed.loc[pid, "Assists/G"])
    if d: pov[str(pid)] = d
    else: pov.pop(str(pid), None)
st.markdown(f"Dressed runners: **{len(dressed)}**")

st.subheader("Goalie")
gks = ro[ro.pos == "G"].player.dropna().astype(int).tolist()
gks = sorted(set(gks) | ({lu["goalie"]} if lu["goalie"] else set()))
names = {g: f"{c.names.get(g, g)} (save% rating {c.GR.sv.get(g, c.lg - 0.01):.3f})" for g in gks}
default = lu["goalie"] if lu["goalie"] in gks else gks[0]
gsel = st.selectbox("Starting goalie", gks, index=gks.index(default), format_func=names.get)
auto = LU.project_lineup(team, c.asof, T["player_games"], T["goalie_games"], T["rosters"], c.RR, c.GR, T["injuries"], {})["goalie"]
if gsel != auto: tov["goalie"] = int(gsel)
else: tov.pop("goalie", None)
gv = ov.setdefault("goalie_sv", {})
cur = float(gv.get(str(gsel), c.GR.sv.get(gsel, c.lg - 0.01)))
new = st.number_input(f"Save % rating (league average {c.lg:.3f})", 0.70, 0.86, cur, 0.001, format="%.3f")
if abs(new - c.GR.sv.get(gsel, c.lg - 0.01)) > 1e-6: gv[str(gsel)] = new
else: gv.pop(str(gsel), None)

st.divider()
c1, c2, c3 = st.columns(3)
c1.download_button("Download overrides", json.dumps(ov, indent=1), "nll_overrides.json", "application/json")
up = c2.file_uploader("Load overrides", type="json", label_visibility="collapsed")
if up is not None and c2.button("Apply uploaded overrides"):
    st.session_state.ov = json.loads(up.read()); st.rerun()
if c3.button("Reset all overrides"):
    st.session_state.ov = {}
    for k in list(st.session_state):
        if str(k).startswith("ed_"): del st.session_state[k]
    st.rerun()
