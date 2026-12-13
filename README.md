# NLL Projections

Game lines, player props, and season projections for the National Lacrosse League (box lacrosse).
Built from public data only.

- **App:** `streamlit run app/nll_app.py`
- **Refresh:** `python -m nll.refresh` (GitHub Action `refresh.yml` runs it several times a day and commits `data/`)
- **Research:** `research/NLL_RESEARCH.md` (data sources, reliability, predictability) plus the scripts behind it

## Layout
| Path | What |
|---|---|
| `nll/sources.py` | Scrapers: nllstats.com dump, NLL schedule feed, nll.com box scores, rosters, injury reports |
| `nll/lake.py` | Builds `data/lake/*.parquet` (games, player games, goalie games, players, rosters, injuries, schedule) |
| `nll/ratings.py` | Player / goalie / team ratings as of a date |
| `nll/model.py` | Expected goals, score distribution, overtime, player prop simulation |
| `nll/lineups.py` | Projected lineups (last lineup, injury report, roster refill, overrides) |
| `nll/project.py` | Upcoming games, props, season simulation, player season totals |
| `nll/backtest.py`, `nll/fit.py` | Walk-forward features and model fit (`data/lake/model_coef.json`, `params.json`) |
| `nll/retro.py` | Per-game projections for finished games (players who dressed / projected lineup), feeds Results and History |
| `nll/store.py` | User overrides: GitHub gist on Streamlit Cloud (`gist_id`, `github_token` secrets) or a local file |
| `nll/refresh.py` | One full refresh: lake, grading, retro for new finals, projections, pre-game freeze |
| `app/nll_app.py` | Streamlit app (pages + navigation); `app/core.py` shared state/pickers/tables; `app/ui.py` design system (shared with the PLL tools) |

## Data
- **History:** nllstats.com database (2006 onwards).
- **Recent games:** official nll.com box scores (parsed into `data/nllcom/`).
- **Lineup inputs:** current rosters and the weekly NLL injury report.
- **Frozen projections:** projections are frozen before each game in `data/prematch/` for grading.

## App pages
- **Today:** Slate (board cards), Game (lines, players, goalies, chart, projected vs actual, box score, matchup history, lineup editor), Props, Lineups, Player, Trends
- **Season:** Standings (playoff odds), Playoffs (bracket odds), Player totals, Teams (depth chart, roster & ratings, schedule, stats, season overrides)
- **League:** Results (every finished game with its pre-game projection and box score), Leaders, Team stats
- **Research:** History (frozen live record + backtest, prop calibration), How it works

## Overrides (input ratings, real units)
Per game: scratch/add players, goalie and save %, player shot/shooting/assist/LB/CTO/TO/PIM rates, team attack/defence goals.
Season: team strength, roster moves, games missed. Stored in a gist on Streamlit Cloud so every visitor sees the same set.

## Streamlit Cloud
Main file `app/nll_app.py`, Python 3.12. Optional secrets for shared overrides: `gist_id`, `github_token` (gist scope).

## Analytics app
A separate stats-only app (no projections, no odds), laid out like the PLL Analytics app: `streamlit run analytics_app.py`
(Streamlit Cloud main file `analytics_app.py`). Reads the same `data/lake/` tables.
- **League:** Home, League overview, Schedule & results, Game Center (box score, scoring flow, scoring summary, penalties), Leaderboards
- **Teams:** Team profiles, Team styles, Compare teams, Matchup history
- **Players:** Player ratings (GAR), Player profiles, Assist network, Goalies & specialists, Compare players
- **Reference:** Stat definitions (including what NLL data can't support), Data checks

**GAR** (`analytics/ratings.py`) = goals added per game above a replacement player at the same position, one scale for
forwards, transition, defence and goalies, in the spirit of PLL performance PAR. Checks: `python research/analytics_rating_check.py`.
Headless page test: `python research/smoke_analytics.py`.
