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
| `nll/refresh.py` | One full refresh: lake, grading, projections, pre-game freeze |
| `app/` | Streamlit app |

## Data
- **History:** nllstats.com database (2006 onwards).
- **Recent games:** official nll.com box scores (parsed into `data/nllcom/`).
- **Lineup inputs:** current rosters and the weekly NLL injury report.
- **Frozen projections:** projections are frozen before each game in `data/prematch/` for grading.
