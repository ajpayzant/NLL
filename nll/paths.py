from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LAKE = DATA / "lake"            # committed parquet tables the app reads
NLLCOM = DATA / "nllcom"        # committed parsed nll.com box scores (json per game)
CACHE = DATA / "cache"          # not committed: raw downloads
PREMATCH = DATA / "prematch"    # committed frozen pre-game projections (for grading)
OVERRIDES = DATA / "overrides"
for p in (LAKE, NLLCOM, CACHE, PREMATCH, OVERRIDES):
    p.mkdir(parents=True, exist_ok=True)
CURRENT_SEASON_ID = 226         # nll.com / aordev season id for 2026-27
CURRENT_SEASON = 2027           # season label = year it ends (nllstats convention)


def season_id(season: int) -> int:
    """aordev season id for a season label (2027 -> 226, 2026 -> 225, ... 2023 -> 222)."""
    return 226 - (CURRENT_SEASON - season)
