"""Open every page headless (APP_PAGE=<key>) with AppTest and report exceptions."""
import os, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
PAGES = ["slate", "game", "props", "lineups", "player", "trends", "standings", "playoffs", "season", "teams", "results",
         "leaders", "team_stats", "history", "model"]
bad = 0
for p in (sys.argv[1:] or PAGES):
    os.environ["APP_PAGE"] = p
    at = AppTest.from_file(str(ROOT / "app" / "nll_app.py"), default_timeout=600)
    at.run()
    errs = [str(e.value)[:400] for e in at.exception]
    bad += bool(errs)
    print(f"{p:12s}", "OK" if not errs else errs, flush=True)
sys.exit(1 if bad else 0)
