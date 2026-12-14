"""Exhaustive-ish sweep of the Analytics app: drive every main selector through its values with AppTest and
report every exception (page, widget, value, error). Slower than smoke_analytics.py; run before releases.

    python research/sweep_analytics.py               # all sections
    python research/sweep_analytics.py players teams  # some
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "analytics_app.py")
FAILS: list[tuple] = []


def app(page: str) -> AppTest:
    os.environ["APP_PAGE"] = page
    at = AppTest.from_file(APP, default_timeout=900)
    at.run()
    check(at, page, "open", "")
    return at


def check(at, page, widget, value):
    for e in at.exception:
        msg = str(e.value).splitlines()[0][:300] if e.value else str(e)[:300]
        FAILS.append((page, widget, value, msg))
        print(f"  FAIL {page} | {widget}={value!r} | {msg}", flush=True)


def w(at, kind: str, key: str):
    try:
        return getattr(at, kind)(key=key)
    except Exception:  # noqa: BLE001
        return None


def tabs_all(at, page, label=""):
    # AppTest renders every tab's content on each run, so exceptions in any tab surface already
    return


def sweep_values(at, page, kind, key, values, after=None, every=1):
    el = w(at, kind, key)
    if el is None:
        print(f"  (no {kind} {key} on {page})")
        return
    for i, v in enumerate(values):
        if i % every:
            continue
        try:
            (el.set_value(v) if kind != "multiselect" else el.set_value(v)).run()
        except Exception as e:  # noqa: BLE001
            FAILS.append((page, key, v, f"driver: {type(e).__name__}: {e}"[:300]))
            print(f"  FAIL {page} | {key}={v!r} | driver {e}", flush=True)
            at = app(page)
            el = w(at, kind, key)
            continue
        check(at, page, key, v)
        if after:
            after(at, v)
        el = w(at, kind, key)
        if el is None:
            at = app(page)
            el = w(at, kind, key)
    return at


def opts(at, kind, key):
    el = w(at, kind, key)
    return list(range(len(el.options))) if el is not None else []


def bopts(el):
    """button_group (segmented_control/pills) option labels."""
    if type(el).__name__ == "Radio":
        return list(el.options)
    o = el.proto.options
    return [x.content if hasattr(x, "content") else x for x in o]


from streamlit.testing.v1.element_tree import ButtonGroup as _BG


class _BGLabel(_BG):
    """ButtonGroup that sends a chosen option label as-is (no need to know the Python value behind it)."""
    @property
    def formatted_values(self):
        return [self._label]


from streamlit.testing.v1.element_tree import Selectbox as _SB
from streamlit.proto.WidgetStates_pb2 import WidgetState as _WS


class _SBIndex(_SB):
    """Selectbox that sends option i's label as-is (AppTest's select_index breaks with a format_func)."""
    @property
    def _widget_state(self):
        ws = _WS()
        ws.id = self.id
        ws.string_value = self.options[self._idx]
        return ws


def sidx(el, i):
    el.__class__ = _SBIndex
    el._idx = i
    el._value = el.options[i]
    return el


def bset(el, label):
    el.__class__ = _BGLabel
    el._label = label
    el._value = label            # marks the widget as changed
    return el


def pick(at, kind, key, i):
    """select option i (AppTest options are formatted labels, so go by index)."""
    el = w(at, kind, key)
    if kind == "selectbox":
        return sidx(el, i).run()
    return el.set_value(list(el.options)[i]).run()


# ---------------------------------------------------------------- sections
def players():
    at = app("players")
    tg = w(at, "toggle", "pp_active")
    if tg is not None:
        tg.set_value(False).run()
    el = w(at, "selectbox", "pp_player")
    vals = [o for o in el.options]
    print(f"players: {len(vals)} in picker")
    # AppTest selectbox options are the formatted labels; map back by index
    t0 = time.time()
    lo, hi = int(os.environ.get("LO", 0)), int(os.environ.get("HI", 10**6))
    for i in range(lo, min(hi, len(vals))):
        el = w(at, "selectbox", "pp_player")
        try:
            sidx(el, i).run()
        except Exception as e:  # noqa: BLE001
            FAILS.append(("players", "pp_player", vals[i], f"driver {e}"[:300]))
            at = app("players")
            w(at, "toggle", "pp_active").set_value(False).run()
            continue
        check(at, "players", "pp_player", vals[i])
        if i % 50 == 0:
            print(f"  {i}/{len(vals)} {time.time() - t0:.0f}s", flush=True)
    # every season + playoff scope for a few well-known players
    for name in ("Jeff Teat", "Dhane Smith", "Christian Del Bianco", "Mitch Jones", "Zach Currier"):
        el = w(at, "selectbox", "pp_player")
        hit = [k for k, o in enumerate(el.options) if o.startswith(name)]
        if not hit:
            continue
        sidx(el, hit[0]).run()
        check(at, "players", "pp_player", name)
        for scope in ("Playoffs", "Regular season"):
            sc = next((x for x in at.get("button_group") if x.key == "pp_scope"), None)
            if sc is not None:
                bset(sc, scope).run()
                check(at, "players", "pp_scope", f"{name}/{scope}")
        seg = [s for s in at.get("button_group") if str(s.key).startswith("pp_season_")]
        if seg:
            for sv in bopts(seg[0]):
                seg = [s for s in at.get("button_group") if str(s.key).startswith("pp_season_")]
                bset(seg[0], sv).run()
                check(at, "players", "pp_season", f"{name}/{sv}")
        ch = [s for s in at.get("button_group") if str(s.key).startswith("pp_chart_")]
        if ch:
            for sv in bopts(ch[0]):
                ch = [s for s in at.get("button_group") if str(s.key).startswith("pp_chart_")]
                bset(ch[0], sv).run()
                check(at, "players", "pp_chart", f"{name}/{sv}")


def teams():
    at = app("teams")
    keys = [s.key for s in at.selectbox]
    print("teams selectboxes:", keys)
    sk = next((k for k in keys if "season" in str(k)), None)
    tk = next((k for k in keys if "team" in str(k)), None)
    seasons = opts(at, "selectbox", sk)
    for s in seasons:
        pick(at, "selectbox", sk, s)
        check(at, "teams", sk, s)
        for t in opts(at, "selectbox", tk):
            pick(at, "selectbox", tk, t)
            check(at, "teams", tk, f"{s}/{t}")
        scope = [x for x in at.get("button_group") if "scope" in str(x.key) or "Games" == x.label]
        if scope:
            bset(scope[0], "Playoffs").run()
            check(at, "teams", "scope", f"{s}/Playoffs")
            for t in opts(at, "selectbox", tk):
                pick(at, "selectbox", tk, t)
                check(at, "teams", tk, f"{s}/PO/{t}")
            scope = [x for x in at.get("button_group") if "scope" in str(x.key) or "Games" == x.label]
            bset(scope[0], "Regular season").run()


def games():
    at = app("game")
    seasons = opts(at, "selectbox", "gc_season")
    for s in seasons:
        pick(at, "selectbox", "gc_season", s)
        sv = w(at, "selectbox", "gc_season").value
        check(at, "game", "gc_season", s)
        gk = [x for x in at.selectbox if str(x.key).startswith("gc_game_")]
        if not gk:
            continue
        n = len(gk[0].options)
        step = 1 if int(str(sv)[:4]) >= 2022 else max(1, n // 12)     # every game in the box-score era, a sample before
        for i in range(0, n, step):
            gk = [x for x in at.selectbox if str(x.key).startswith("gc_game_")]
            sidx(gk[0], i).run()
            check(at, "game", "gc_game", f"{sv}/{i}")


def matchup():
    at = app("matchup")
    teams_ = opts(at, "selectbox", "mu_a")
    for a in teams_:
        pick(at, "selectbox", "mu_a", a)
        check(at, "matchup", "mu_a", a)
        for b in opts(at, "selectbox", "mu_b"):
            pick(at, "selectbox", "mu_b", b)
            check(at, "matchup", "mu_b", f"{a}/{b}")


def season_pages():
    for page in ("leaderboards", "ratings", "specialists", "schedule", "league", "styles", "assists", "compare_players",
                 "compare_teams", "home", "guide", "qa"):
        at = app(page)
        for sb in list(at.selectbox) + list(at.get("button_group")) + list(at.radio):
            if sb.key is None:
                continue
            kind = type(sb).__name__
            for v in range(len(sb.options) if kind == "Selectbox" else len(bopts(sb))):
                el = next((x for x in list(at.selectbox) + list(at.get("button_group")) + list(at.radio) if x.key == sb.key), None)
                if el is None:
                    break
                try:
                    (sidx(el, v) if kind == "Selectbox" else (el.set_value(bopts(el)[v]) if kind == "Radio" else bset(el, bopts(el)[v]))).run()
                except Exception as e:  # noqa: BLE001
                    FAILS.append((page, sb.key, v, f"driver {e}"[:300]))
                    at = app(page)
                    continue
                check(at, page, sb.key, v)
        print(f"{page}: done", flush=True)


SECTIONS = {"players": players, "teams": teams, "games": games, "matchup": matchup, "pages": season_pages}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        t = time.time()
        print(f"== {name}", flush=True)
        try:
            SECTIONS[name]()
        except Exception:  # noqa: BLE001
            FAILS.append((name, "sweep", "", traceback.format_exc()[-400:]))
            print(traceback.format_exc())
        print(f"== {name} {time.time() - t:.0f}s, fails so far {len(FAILS)}", flush=True)
    print("\nTOTAL FAILS", len(FAILS))
    seen = set()
    for f in FAILS:
        k = (f[0], f[3])
        if k not in seen:
            seen.add(k)
            print(" ", f)
    sys.exit(1 if FAILS else 0)
