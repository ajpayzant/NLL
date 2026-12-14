# NLL

Two Streamlit apps for the National Lacrosse League (box lacrosse), built from public data only and sharing one data
pipeline:

- **Projections** — game lines, player props, lineups, season and playoff odds, graded history. `streamlit run projections_app.py`
- **Analytics** — stats only (no projections or odds): league, teams, players, GAR ratings. `streamlit run analytics_app.py`

## Layout
| Path | What |
|---|---|
| `projections_app.py` | Projections app: every page + navigation |
| `projections/` | Projections helpers: `core.py` (data loading, pickers, game board, overrides), `ui.py` (design system shared with the PLL tools and the Analytics app), `propgrade.py` (History → Prop grading), `gametabs.py` (Game tabs: quarters & goal scorer, same-game parlay, correlations, line history, BOSS export), `trends.py` (Trends tabs) |
| `analytics_app.py` | Analytics app: navigation |
| `analytics/` | Analytics helpers (`data.py`, `page.py`, `ratings.py`) and `pages/` (one file per page) |
| `nll/` | Shared pipeline + model (below) |
| `assets/logos/` | Logos for folded franchises / teams nll.com no longer shows (embedded, no outside request) |
| `data/lake/` | Parquet tables both apps read (committed; rebuilt by the refresh workflow) |
| `data/nllcom/` | Parsed official nll.com box scores |
| `data/prematch/` | Final pre-game projections (one file per game, last save before start) for grading |
| `tests/` | Headless checks: `smoke_app.py`, `smoke_deep.py`, `smoke_analytics.py` (open every page), `smoke_features.py` (every Game tab, parlays, line history, undo, faceoffs, season tools), `sweep_*.py` (drive every selector), `check_names.py` (no ids / blank names in tables) |
| `research/` | Model research scripts and `NLL_RESEARCH.md` (data sources, reliability, predictability) |

### `nll/`
| File | What |
|---|---|
| `sources.py`, `http.py` | Scrapers: nllstats.com dump, NLL schedule feed, nll.com box scores, rosters, injury reports |
| `transactions.py` | Official transactions log → hold out / IR / protected / suspended lists |
| `lake.py` | Builds `data/lake/*.parquet` |
| `ratings.py`, `model.py` | Player / goalie / team ratings; expected goals, score and prop simulation |
| `lineups.py` | Projected lineups (last game, injury report, roster refill, overrides) |
| `project.py` | Upcoming games, props, season simulation, player season totals |
| `backtest.py`, `fit.py`, `retro.py` | Walk-forward fit and per-game backtest projections (Results, History) |
| `grading.py` | Final pre-game saves (with overrides), per-game save history (`data/prematch/history/`) and prop grading |
| `sgp.py` | Same-game parlay legs, joint true probability and correlations from one game's simulations |
| `boss.py` | BOSS Tool JSON export (same format as the PLL tool, schema 3) |
| `store.py` | User overrides: GitHub gist on Streamlit Cloud, local file otherwise |
| `brand.py`, `paths.py` | Team names, colours, logos; data paths and current season |
| `refresh.py` | One full refresh: lake → grading → backtest for new finals → projections → early pre-game save |

## Workflows
- `refresh.yml` — full refresh every 3 hours; commits `data/`.
- `freeze.yml` — on game days every 30 minutes: re-saves the final pre-game projection (with the saved overrides) for
  games starting soon and grades finished ones, so the graded projection is the one from just before puck drop.

## Overrides (input ratings, real units)
Per game: dress/scratch, add any player, position (plays as), starting goalie and save %, player shot / shooting /
assist / loose-ball / caused-turnover rates, team strength (goals scored / allowed per game, absolute; stored as goals
added to the model's value). Season: team strength, depth chart (dress + position), remaining goalie starts split,
roster moves, games missed, activate hold-out players. Every change can be undone one by one (Lineups → Changes,
Teams → All changes). Shared through a gist when the secrets are set.

## Streamlit Cloud
Two apps from this repo, Python 3.12: main file `projections_app.py` and main file `analytics_app.py`.
Secrets (Projections, for shared overrides): `gist_id`, `github_token` (fine-grained, Gists read/write).
Optional: `analytics_url` (sidebar link to the Analytics app; default https://nll-analytics.streamlit.app).
Repo secrets (Actions, so pre-game saves use the same overrides): `GIST_ID`, `GIST_TOKEN`.
