import pandas as pd
import streamlit as st

from common import header, lake

header("Model & Data", "Where the data comes from, how the model works, and how well it does.")
m = lake("meta")
if len(m):
    r = m.iloc[0]
    st.caption(f"Data built {pd.Timestamp(r.built):%Y-%m-%d %H:%M} UTC · nllstats.com snapshot: {r.nllstats_stamp} · "
               f"{int(r.games):,} games · {int(r.live_filled)} recent games filled from nll.com box scores")
st.markdown("""
### Data (all public, no login)
| Source | Used for | Coverage |
|---|---|---|
| **nllstats.com** database (fan-run, updated about weekly) | History: every player's game line (G, A, shots, loose balls, turnovers, caused turnovers, blocks, PIM, faceoffs; goalie shots, saves, minutes), goals with time/assists/PP/SH/EN, penalties, positions | Games 2006 onwards (about 2,100 games) |
| **nll.com box scores** | Official box scores for games newer than the nllstats snapshot; cross-checks | 2022-23 onwards |
| **NLL schedule feed** | Schedule, results, playoff rounds | All seasons |
| **nll.com players page** | Current rosters and positions | Current |
| **NLL weekly injury report** | Out / Doubtful / Questionable players | 2025-26 playoffs onwards |

Checks: player goals add up to the final score in 99.9% of games; nllstats and nll.com agree on 98.6% of team goal totals and 96% of
team shot totals (assists, loose balls and turnovers run about 2% higher in nllstats, which appears to use corrected game sheets).

### Player ratings
Per-game rates over the last four seasons with a one-year half-life, shrunk toward the position average (Forward / Transition /
Defence) by how repeatable each stat is:

| Stat | Year-to-year repeat (F/T) | Shrinkage |
|---|---|---|
| Shots per game | 0.79 | light (4 games of average) |
| Shooting % | 0.10-0.16 | heavy (120 shots of average) |
| Assists per game | 0.73-0.75 | 6 games |
| Goalie save % | 0.21 | very heavy (700 shots of average) |

A player with no NLL games starts at 80% of the position average.

### Game model
Each team's expected goals come from a log-linear Poisson model fitted on 2016-2026 games (each game predicted only from data
before it):
- **team score rating**: a recency-weighted fit of goals for and against (two-year half-life),
- **lineup scoring**: the sum of the dressed runners' goal ratings, scaled to the current scoring level,
- **opposing goalie**: (1 − save % rating) relative to league average,
- **opposing defence**: shots allowed per game relative to league average (team, shrunk),
- **home**: small (about 0.2 goals; home edge has nearly vanished in recent seasons).

Scores are simulated as independent Poisson (measured correlation 0.03) with extra weight on regulation ties so their frequency
matches history (11.3%); ties go to sudden-death overtime (home wins 51%).

### Player props
Team goals from the game model are split over the dressed runners by share = goal rating^1.15 (the exponent was fitted so star
tails match history). Assists: team assists (1.56 per goal) split by assist rating^1.15. Shots: team shots (lineup shot rating x
opposing defence) split by shot rating^1.15. Goalie saves = opponent shots − goals allowed.

### Lineups
Default lineup = the team's most recent dressed lineup (90.5% of runners carry over game to game, the starting goalie 86%),
minus Out/Doubtful players on the latest official injury report, refilled from the current roster with the best projected player
at the same position. Everything can be overridden on **Lineups & Overrides**.

### Season
5,000 simulations of the remaining schedule with current lineups; top 8 make the playoffs (tiebreak: goal difference).

### Accuracy (walk-forward 2016-2026)
| | Scores only | This model | Ceiling |
|---|---|---|---|
| Margin correlation | 0.26 | 0.30 | about 0.33 |
| Total correlation | 0.18 | 0.25 | |
| Player points correlation | | 0.73 | |
| Player shots correlation | | 0.83 | |

### Things to watch
- Scoring level is falling (about 23 goals per game in 2023-25, 21.5 in 2025-26): it is re-estimated from the last 200 days.
- nllstats.com is a single fan-run source; nll.com box scores fill and check recent games.
- No pre-game lineup feed: check lineups and goalie starts on game day.
""")
