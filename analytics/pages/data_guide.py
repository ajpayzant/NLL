"""Stat definitions: what every stat means, where it comes from, and what the data can't do."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Stat definitions", "What each stat means, where it comes from, and what NLL box scores can't tell us.",
            kicker="Reference")
t1, t2, t3, t4 = st.tabs(["Player stats", "Team & goalie stats", "Sources & coverage", "Not available"])
with t1:
    st.dataframe(pd.DataFrame([
        ("G / A / PTS", "Goals, assists (up to two per goal), points = G + A", "every season"),
        ("SOG", "Shots on goal: goals plus saved shots. Missed and blocked shots are not counted", "2005-06 on (usable from 2006)"),
        ("SH%", "Shooting %: goals ÷ shots on goal", ""),
        ("LB", "Loose balls: possession gained of a ball on the floor (box lacrosse's ground balls)", ""),
        ("TO", "Turnovers: possession lost by the player", ""),
        ("CTO", "Caused turnovers: forcing an opponent to lose the ball", ""),
        ("BLK", "Blocked shots", "2021-22 on"),
        ("PIM", "Penalty minutes", ""),
        ("PPG / SHG", "Power-play and short-handed goals", ""),
        ("FO / FO%", "Faceoffs won / taken, recorded only for the players who take them", "about 10% of player lines"),
        ("Position", "F forward · T transition · D defence · G goalie (nllstats.com, else nll.com roster)", ""),
        ("GAR / GAR/g", "Goals added above replacement, total and per game: see Player ratings → How it works", "2005-06 on"),
    ], columns=["Stat", "Definition", "Coverage"]), hide_index=True, width="stretch")
with t2:
    st.dataframe(pd.DataFrame([
        ("GF / GA", "Goals for / against (overtime goals included)"),
        ("Diff/G", "Goal difference per game"),
        ("Exp W%", "Pythagorean expectation: GF^2.2 ÷ (GF^2.2 + GA^2.2)"),
        ("Shot share", "Own shots on goal ÷ both teams' shots on goal"),
        ("Loose-ball share", "Own loose balls ÷ both teams' loose balls"),
        ("SV%", "Save %: saves ÷ shots on goal faced"),
        ("GAA", "Goals against per 60 minutes in net"),
        ("GSAA", "Goals saved above average: shots faced × (1 − league save %) − goals allowed"),
        ("Start", "A goalie appearance of 30+ minutes"),
        ("Pace", "Shots on goal by both teams per game (Team styles)"),
        ("Assists per goal", "Team assists ÷ team goals: how much a team's offence runs through passing"),
    ], columns=["Stat", "Definition"]), hide_index=True, width="stretch")
with t3:
    m = D.meta()
    st.markdown(f"""
| Source | What | Coverage |
|---|---|---|
| **nllstats.com** database dump (refreshed about weekly; current snapshot {m.get('nllstats_stamp', '?')}) | games, player and goalie game lines, timed goals with assists and PP/SH/EN flags, timed penalties, player bios | scores since 1987; player game lines since 2005-06 |
| **nll.com** game pages | official box scores for the live season (filled in before the dump catches up) | 2022-23 on |
| **nll.com schedule feed** | schedule, scores, venues, playoff rounds | current and recent seasons |
| **nll.com rosters** | current teams, numbers, photos | current |

The app starts in 2005-06, the first season with player game lines. Checks against nll.com: goals match 98.6% of player
lines, shots on goal 96%; nllstats records about 2% more assists, loose balls and turnovers (it uses corrected game sheets).
See **Data checks** for the live numbers.
""")
with t4:
    st.markdown("""
The PLL Analytics app has a few pages this one can't have, because the NLL publishes no play-by-play or tracking feed:

- **Possessions and pace per possession**: no possession counts, so rates are per game (or per shot) instead of per 100 possessions.
- **Shot locations, shot maps and shot types**: shots are box-score totals only; missed and blocked shot attempts are not in the player lines.
- **Time on floor** for runners: not recorded, so per-minute rates exist only for goalies.
- **Faceoffs for most players**: only the faceoff takers' lines carry them.
- **On-ball defence** (screens, picks, defensive stops): invisible in a box score, so defenders are judged on loose balls,
  caused turnovers, blocks, penalties and their share of their goalie's saves.
- **Pre-game lineups**: no feed; the dressed lineup is known after each game (every player on the game sheet is listed).

No betting odds are used anywhere in this app.
""")
