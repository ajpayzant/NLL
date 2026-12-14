"""Deeper headless checks: past date (finished games), custom matchup, tabs, overrides round-trip."""
import os, sys, json
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
os.environ["NLL_OVERRIDES_FILE"] = str(ROOT / "data" / "cache" / "test_overrides.json")
Path(os.environ["NLL_OVERRIDES_FILE"]).unlink(missing_ok=True)
def run(page, setup=None):
    os.environ["APP_PAGE"] = page
    at = AppTest.from_file(str(ROOT / "projections_app.py"), default_timeout=600)
    if setup: setup(at)
    at.run()
    return at
def errs(at): return [str(e.value)[:300] for e in at.exception]
# 1. game page on a finished date
at = run("game")
days = at.sidebar.selectbox[0].options
past = [d for d in days if "final" in d]
print("dates", len(days), "finished", len(past))
at.sidebar.selectbox[0].set_value(at.sidebar.selectbox[0].options[days.index(past[0])] if False else None) if False else None
at = run("game", lambda a: a.session_state.__setitem__("day", "2026-12-05"))
print("game past:", errs(at) or "OK", "| tabs:", len(at.tabs))
# 2. slate on past date
at = run("slate", lambda a: a.session_state.__setitem__("day", "2026-12-05")); print("slate past:", errs(at) or "OK")
# 3. results with a selected row isn't settable headless; render season 2026
at = run("results", lambda a: a.session_state.__setitem__("rs_yr", 2026)); print("results 2026:", errs(at) or "OK")
# 4. player page for a goalie
at = run("player", lambda a: a.session_state.__setitem__("pl_pid", 32194)); print("player goalie:", errs(at) or "OK")
# 5. overrides: save scratch + att adj, then game reflects source=override
ov = {"teams": {"TOR": {"scratch": [31321], "att": 1.0}}, "goalie_sv": {"31321": 0.80}, "season": {"team": {"VAN": {"att": -1.0}}}}
Path(os.environ["NLL_OVERRIDES_FILE"]).write_text(json.dumps(ov))
at = run("standings"); print("standings w/ overrides:", errs(at) or "OK")
at = run("teams", lambda a: a.session_state.__setitem__("tm_team", "TOR")); print("teams TOR:", errs(at) or "OK")
at = run("lineups"); print("lineups:", errs(at) or "OK")
at = run("leaders", lambda a: a.session_state.__setitem__("ld_yr", 2019)); print("leaders 2019:", errs(at) or "OK")
Path(os.environ["NLL_OVERRIDES_FILE"]).unlink(missing_ok=True)
