# NLL projections: data and feasibility research (2026-12-13)

Scripts in `scripts/`, raw caches in `raw/` and `ext/`. Nothing is built yet.

## 1. Data sources (all open, no login)

| Source | What | Coverage |
|---|---|---|
| **nllstats.com** `/json/jsonfiles.zip` (fan-run, ~6.7 MB, refreshed weekly; dump dated 2026-12-06) | games, per-player game lines (G, A, PPG, SHG, SOG, LB, TO, CTO, BLK, PIM, FOW/FOA, goalie GA/SV/shots faced/W/L), timed goals with A1/A2 and PP/SH/EN/game-winner flags, timed penalties, players (F/T/D/G, birthdate, height/weight, draft), jersey numbers, coaches, referees, attendance, schedule | scores 1987+; **player game lines and goals 2005+ (shots usable from 2006)**: about 2,200 regular season games, 81.5k player-games |
| **nll.com game pages** `/game/<id>/` (HTML) | box score by quarter, team SOG/FO/PP/PIM, player lines, goalie W/L/GA/SV/MIN, scoring summary (time, A1/A2, PP), penalty summary | 2022-23 to now (empty shells before that); live for the current season |
| **nllstatsapp.aordev.com** `?data_type=schedule&mode=full&phase=REG\|PO&season_id=N` (JSON) | schedule, scores, status, venue, week, playoff round | 1998-2026 with gaps; season_id 226 = 2026-27 |
| nll.com `/players/` | current rosters with positions, numbers, height/weight | current |
| nll.com admin-ajax `aor_get_all_player_stats` | season totals (already in the sixes warehouse) | 2018-19+ |

- nllstats game rows carry the nll.com game id (`filename`), so the two sources join exactly.
- Checks:
  - nllstats player goals equal the final score in 99.9% of games, and its goal events in 99.8%.
  - Against nll.com for 71 games: goals 98.6% exact and SOG 96%.
  - Assists, LB and TO run about 2% higher in nllstats, probably because it uses corrected official game sheets.
- **Not available anywhere found:** possessions, shot locations, time on floor for runners, and faceoffs by player (only about 10% of rows, the specialists). There is also no pre-game lineup or inactive feed, which is still open.

## 2. How predictable are games?

| | value |
|---|---|
| Goals per game (total) | ~22-23, SD 4.5-5 |
| Game margin SD | ~4.5 |
| Home edge | 0.5-1.2 in the 2000s, **~0.1-0.2 goals the last 2 seasons** (home teams win 50-53%) |
| Overtime | ~10% of games (since 2023) |
| True team-strength SD (season) | **1.5 goals** (team margin per game: reliability 0.67) |
| Team margin year to year | 0.41 (rosters turn over) |

- Best possible correlation between projected and actual margin is about 0.33 (true SD 1.5 against 4.5 of noise).
- Walk-forward 2016-26 (1,150 games):
  - Scores-only ratings, tuned (2-year half-life, light shrinkage): margin corr 0.256.
  - Adding dressed-lineup offence and starting goalie save %: **0.282**.
  - Totals: corr 0.17 from scores alone, **0.23** with the goalies.
  - Winner picked about 58-60% of the time.
- Game lines will be about as noisy as the PLL: useful, but edges are small. Lineups and goalies are where the gains are.

## 3. How predictable are players? (much better than the PLL)

| Per game | Forward YoY | Transition YoY | Defence YoY |
|---|---|---|---|
| Points | 0.76 | 0.78 | 0.55 |
| Shots | 0.79 | 0.79 | 0.72 |
| Shooting % | 0.16 | 0.10 | 0.01 |

- Goalie save %: year-to-year correlation 0.21. The observed SD is 0.021 against 0.016 of binomial noise, so shrink heavily.
- Per-game counts are close to Poisson (variance/mean 0.9-1.1).
- Simple walk-forward prop model, 2023-26, 12.3k forward/transition games:

  | Stat | corr |
  |---|---|
  | Points | 0.73 |
  | Shots | 0.83 |
  | Assists | 0.65 |
  | Goals | 0.57 |
  | Loose balls | 0.57 |

- Overall over-rates are calibrated, but the **star tails are too low**: top decile P(7+ pts) 26.5% projected vs 34.4% actual, and P(4+ G) 13.5% vs 18.0%. The cause is too much shrinkage and no team-total link, which is the same fix as in the GLG work.

## 4. Proposed model (same shape as the PLL and GLG tools)

1. **Data layer:**
   - nllstats dump for history (2006+).
   - nll.com game pages and schedule feed for the live season.
   - Cross-check each game; join on the nll.com id.
   - Daily refresh by GitHub Action and data release, like the other tools.
2. **Player ratings:** shrunk, recency-weighted per-game rates by position (F/T/D/G):
   - shots plus shrunk finishing;
   - assists per team goal; LB, CTO, TO, PIM;
   - goalie save % shrunk with k ≈ 600 shots.
3. **Game model:**
   - Team expected goals = lineup shot volume × finishing × opponent goalie and defence, blended with team ratings (credibility weighting).
   - Small home edge.
   - Score distribution and correlation fitted from history.
   - Overtime modelled separately (sudden death; regulation vs full-game lines).
4. **Player props:** split the simulated team goals among dressed runners (multinomial, as in GLG) with assists per goal ~1.57. Shots, LB and goalie saves come from the same sims, so props are consistent with game lines.
5. **Season:**
   - Monte Carlo over the remaining schedule: standings, playoff odds (round types come from the feed).
   - Player season totals: rate × expected games.
   - Off-season / roster-move adjustment from player ratings, like predictive PAR.
6. **App pages** mirroring the PLL tool: Game Centre (lines, true odds oX.5), Player props, Depth/lineups with overrides in real units, Season standings and playoff odds, Player season projections, History/backtest.

## 5. Risks / open items

- nllstats.com is a single fan-run source. Keep nll.com as the live source and backup; nll.com alone gives 2022-23+ only.
- Pre-game lineups: no feed found yet. Options are a roster/transactions scrape plus "last game's lineup" defaults, with user overrides. The model's accuracy depends on this.
- No time-on-floor data, so usage is inferred from shots and points share.
- Rosters, expansion and relocation (14 teams) make year-to-year team carryover weak, so season projections must be roster-based.

## 6. Extra checks (2026-12-13, second pass)

- Every team-game lists 18-19 players (the full game-sheet roster, including the ~5% of runners with no stats), so the **dressed lineup for every past game is known** even though there is no pre-game feed.
- Goalie seconds played are recorded on every goalie row. A second goalie appears in 24% of team-games.
- Since 2022: power-play goals are 16.8% of goals, shorthanded 3.5%, empty-net 1.0%. Overtime decided 10.6% of games from 2023.
- The league has 12 teams in 2026-27 (14-15 from 2022-26). Scoring is trending down: 21.5 goals per game in 2025-26 and ~20.9 so far.
- The nllstats dump is refreshed about weekly (current file dated 2026-12-06), so the live season has to come from nll.com.

## Preseason backtest (2014-2026, `research/preseason_backtest.py`)
Ratings from games before opening night, opening-night lineups, the app's season simulation on the real schedule;
128 team-seasons over 11 seasons.
- Season wins: model miss 2.27 wins per team (18 games) vs 2.23 for last season's record pulled halfway to .500,
  2.42 for everyone 9-9 and 2.62 for last season's record as-is; correlation with actual wins 0.38.
- Champion: average 14% on the eventual champion (uniform 9%), log loss 2.13 vs 2.43; champion in the model's top
  3 in 6 of 11 seasons, favourite won 2 of 11. Title odds are well calibrated below 20%; favourites above 20% won
  18% of the time against 25% priced.
- Playoffs: beats the base rate in the current format (2022-26 Brier 0.219 vs 0.247), not before.
- Strength uncertainty: the season simulation's team-strength shock was a flat 0.6 goals; preseason the 10-90% win
  range held the actual result only 72% of the time. Now 1.0 x share of the season left: preseason 79%, and
  mid-season coverage unchanged (84-90% at 25/50/75% played). Projected wins unchanged.
