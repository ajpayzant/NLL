"""Sweep the Projections app: every date on Slate / Game / Props / Lineups (every game on the date), every player on
Player, every team on Teams, every season on Results / Leaders / Team stats. Reports every exception.

    python tests/sweep_app.py                 # all
    python tests/sweep_app.py players         # one section (LO/HI env vars chunk the player list)
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_analytics import sidx  # noqa: E402  (index-based selectbox setter)

ROOT = Path(__file__).resolve().parents[1]
os.environ["NLL_OVERRIDES_FILE"] = str(ROOT / "data" / "cache" / "sweep_overrides.json")
Path(os.environ["NLL_OVERRIDES_FILE"]).unlink(missing_ok=True)
FAILS: list[tuple] = []


def app(page, state=None):
    os.environ["APP_PAGE"] = page
    at = AppTest.from_file(str(ROOT / "projections_app.py"), default_timeout=900)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.run()
    check(at, page, "open", state or "")
    return at


def check(at, page, what, val):
    for e in at.exception:
        msg = str(e.value).splitlines()[0][:300] if e.value else str(e)[:300]
        FAILS.append((page, what, val, msg))
        print(f"  FAIL {page} | {what}={val!r} | {msg}", flush=True)


def sb(at, key=None, label=None, sidebar=False):
    pool = at.sidebar.selectbox if sidebar else at.selectbox
    for x in pool:
        if (key and x.key == key) or (label and x.label == label):
            return x
    return None


def dates():
    sys.path.insert(0, str(ROOT / "projections"))
    at = app("slate")
    return list(sb(at, key="day", sidebar=True).options), at


def days_section():
    days, _ = dates()
    print("dates", len(days), flush=True)
    for page in ("slate", "game", "props", "lineups"):
        at = app(page)
        for i in range(len(days)):
            el = sb(at, key="day", sidebar=True)
            sidx(el, i).run()
            check(at, page, "day", days[i])
            if page == "game":                    # every game on that date, plus custom matchup
                g = next((x for x in at.sidebar.selectbox if str(x.key).startswith("game_")), None)
                if g is not None:
                    for j in range(1, len(g.options)):
                        g = next((x for x in at.sidebar.selectbox if str(x.key).startswith("game_")), None)
                        sidx(g, j).run()
                        check(at, page, "game", f"{days[i]}/{g.options[j]}")
        print(f"{page}: done", flush=True)


def players():
    at = app("player")
    el = sb(at, label="Player", sidebar=True)
    n = len(el.options)
    lo, hi = int(os.environ.get("LO", 0)), int(os.environ.get("HI", 10 ** 6))
    print("players", n, flush=True)
    t0 = time.time()
    for i in range(lo, min(hi, n)):
        el = sb(at, label="Player", sidebar=True)
        lab = el.options[i]
        try:
            sidx(el, i).run()
        except Exception as e:  # noqa: BLE001
            FAILS.append(("player", "pid", lab, f"driver {e}"[:300]))
            at = app("player")
            continue
        check(at, "player", "pid", lab)
        if i % 50 == 0:
            print(f"  {i}/{n} {time.time() - t0:.0f}s", flush=True)


def teams():
    at = app("teams")
    for i in range(len(sb(at, key="tm_team").options)):
        sidx(sb(at, key="tm_team"), i).run()
        check(at, "teams", "tm_team", i)
        yr = sb(at, key="tm_stats_yr")
        if yr is not None:
            for j in range(len(yr.options)):
                sidx(sb(at, key="tm_stats_yr"), j).run()
                check(at, "teams", "tm_stats_yr", f"{i}/{j}")
    print("teams: done", flush=True)
    at = app("standings")
    for i in range(len(sb(at, key="st_team").options)):
        sidx(sb(at, key="st_team"), i).run()
        check(at, "standings", "st_team", i)
    print("standings: done", flush=True)


def seasons():
    for page, key in (("results", "rs_yr"), ("leaders", "ld_yr"), ("team_stats", "ts_yr"), ("trends", "tr_stat")):
        at = app(page)
        el = sb(at, key=key)
        if el is None:
            print(f"  (no {key} on {page})")
            continue
        for i in range(len(el.options)):
            sidx(sb(at, key=key), i).run()
            check(at, page, key, el.options[i])
            for other in [x for x in at.selectbox if x.key and x.key != key]:
                for j in range(len(other.options)):
                    o = sb(at, key=other.key)
                    if o is None:
                        break
                    sidx(o, j).run()
                    check(at, page, other.key, f"{el.options[i]}/{o.options[j]}")
        print(f"{page}: done", flush=True)
    for page in ("playoffs", "season", "history", "model"):
        app(page)


SECTIONS = {"days": days_section, "players": players, "teams": teams, "seasons": seasons}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        t = time.time()
        print(f"== {name}", flush=True)
        try:
            SECTIONS[name]()
        except Exception:  # noqa: BLE001
            FAILS.append((name, "sweep", "", traceback.format_exc()[-500:]))
            print(traceback.format_exc())
        print(f"== {name} {time.time() - t:.0f}s, fails so far {len(FAILS)}", flush=True)
    print("\nTOTAL FAILS", len(FAILS))
    seen = set()
    for f in FAILS:
        if (f[0], f[3]) not in seen:
            seen.add((f[0], f[3]))
            print(" ", f)
    sys.exit(1 if FAILS else 0)
