"""Exercise the newer features headless: every Game tab (SGP with several legs, correlations, quarters, line history
with fake saves, BOSS), faceoff props, Lineups changes + undo, team strength, Trends tabs, Teams depth / goalies /
all changes, season as-of + overrides toggle, Playoffs bracket, Player prop lines, History prop grading.

    python tests/smoke_features.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["NLL_OVERRIDES_FILE"] = str(ROOT / "data" / "cache" / "feat_overrides.json")
HIST = ROOT / "data" / "cache" / "feat_history"
os.environ["NLL_HISTORY_DIR"] = str(HIST)
Path(os.environ["NLL_OVERRIDES_FILE"]).unlink(missing_ok=True)
shutil.rmtree(HIST, ignore_errors=True)
FAIL = []
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run(page, state=None, at=None):
    os.environ["APP_PAGE"] = page
    if at is None:
        at = AppTest.from_file(str(ROOT / "projections_app.py"), default_timeout=900)
        for k, v in (state or {}).items():
            at.session_state[k] = v
    at.run()
    return at


def ok(at, what):
    e = [str(x.value)[:300] for x in at.exception]
    print(f"{what:44s}", "OK" if not e else e, flush=True)
    if e:
        FAIL.append((what, e))
    return not e


def text(at):
    return " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)


# upcoming game on the first date
at = run("game")
day = at.session_state["day"]
gk = f"game_{day}"
gid = at.session_state[gk] if gk in at.session_state else None
from nll import project as PJ  # noqa: E402
from nll import grading as GR  # noqa: E402
T = PJ.load()
s = T["schedule"]
row = s[s.nll_id == gid].iloc[0] if gid else s[s.status != "COMP"].iloc[0]
home, away = row.home, row.away
print("game", away, "@", home, day)

for tab in ["Players", "Goalies", "Quarters & goal scorer", "Same-game parlay", "Correlations", "Chart",
            "Projected vs actual", "Box score", "Matchup history", "Line history", "BOSS export", "Edit lineup"]:
    at = run("game", {"game_tab": tab})
    ok(at, f"game tab {tab}")
    if tab == "Line history":
        assert "No saves yet" in " ".join(str(i.value) for i in at.info), "expected empty history"

# Faceoffs view on Players
at = run("game", {"game_tab": "Players", "game_view": "Faceoffs"})
ok(at, "game Players / Faceoffs view")
df = [d.value for d in at.dataframe if "FOW" in d.value.columns][0]
print("   faceoff rows", len(df), list(df.columns)[:10])
assert "FOW" in df.columns and len(df) >= 1

# SGP: add 4 legs through the UI
at = run("game", {"game_tab": "Same-game parlay"})
for kind, setup in [("Moneyline", None), ("Total", None), ("Player prop", None), ("First goal scorer", None)]:
    at.selectbox(key=[k for k in [w.key for w in at.selectbox] if k and k.startswith("sgp_kind_")][0]).set_value(kind)
    at = run("game", at=at)
    btn = [b for b in at.button if b.key and b.key.startswith("sgp_add_")][0]
    btn.click()
    at = run("game", at=at)
    ok(at, f"sgp add {kind}")
legs_key = [k for k in at.session_state.filtered_state if str(k).startswith("sgp_legs_")][0]
legs = at.session_state[legs_key]
print("   legs", len(legs), [l["type"] for l in legs])
assert len(legs) == 4
tiles = " ".join(str(h.proto.body) for h in at.get("html"))
assert "Parlay true odds" in tiles and "Correlation effect" in tiles
# quarter leg too
at.selectbox(key=[w.key for w in at.selectbox if w.key and w.key.startswith("sgp_kind_")][0]).set_value("Quarter / half")
at = run("game", at=at)
[b for b in at.button if b.key and b.key.startswith("sgp_add_")][0].click()
at = run("game", at=at)
ok(at, "sgp add quarter leg")
assert len(at.session_state[legs_key]) == 5
[b for b in at.button if b.key and b.key.startswith("sgp_rm_")][0].click()
at = run("game", at=at)
ok(at, "sgp remove leg")
assert len(at.session_state[legs_key]) == 4

# SGP maths directly: correlated legs
c = PJ.Context(T, day)
g = c.game(home, away, {}, n_sims=4000, game_id=row.nll_id, keep_draws=True)
from nll import sgp  # noqa: E402
D = g["draws"]
star = int(g["players"][g["players"].Pos != "G"].nlargest(1, "pts").player.iloc[0])
team = g["players"].set_index("player").Team[star]
side = "home" if team == home else "away"
r1 = sgp.price(D, [{"type": "prop", "player": star, "stat": "pts", "ou": "over", "line": 4.5},
                   {"type": "team_total", "side": side, "ou": "over", "line": 11.5}])
r2 = sgp.price(D, [{"type": "prop", "player": star, "stat": "pts", "ou": "over", "line": 4.5},
                   {"type": "moneyline", "side": "away" if side == "home" else "home"}])
print(f"   star o4.5 pts + team o11.5: effect x{r1['effect']:.2f}; + opponent ML: x{r2['effect']:.2f}")
assert r1["effect"] > 1.05 and r2["effect"] < 1.0
# draws agree with summary
assert abs(g["players"].set_index("player").pts[star] - sgp._stat(D, star, "pts").mean()) < 1e-9

# Line history: 3 fake saves with changes between them
now = pd.Timestamp.now(tz="UTC")
st_ = pd.Timestamp(row.start_utc)
st_ = st_.tz_localize("UTC") if st_.tzinfo is None else st_.tz_convert("UTC")
g0 = c.game(home, away, {}, n_sims=2000, game_id=row.nll_id)
GR.append_history(row.nll_id, now - pd.Timedelta(hours=5), 600, g0, {}, home, away, "file")
run_ids = list(g0["players"][(g0["players"].Team == home) & (g0["players"].Pos != "G")].player)
ov1 = {"teams": {home: {"scratch": [int(run_ids[0])], "att": 1.0}}}
g1 = c.game(home, away, ov1, n_sims=2000, game_id=row.nll_id)
GR.append_history(row.nll_id, now - pd.Timedelta(hours=3), 400, g1, ov1, home, away, "file")
gks = [int(x) for x in T["rosters"][(T["rosters"].team == away) & (T["rosters"].pos == "G")].player.dropna()]
other = [x for x in gks if x != g1["lineups"][away]["goalie"]]
ov2 = {**ov1, "teams": {**ov1["teams"], away: {"goalie": other[0]}}} if other else ov1
g2 = c.game(home, away, ov2, n_sims=2000, game_id=row.nll_id)
GR.append_history(row.nll_id, now - pd.Timedelta(hours=1), 200, g2, ov2, home, away, "file")
assert len(GR.load_history(row.nll_id)) == 3
at = run("game", {"game_tab": "Line history"})
ok(at, "line history with 3 saves")
md = " ".join(str(m.value) for m in at.markdown)
assert "out:" in md and "Overrides changed" in md, md[:500]
print("   diff lines:", [l.strip()[:80] for l in md.split("- ") if l.strip().startswith((home, away))][:3])

# Props: faceoff stat + label check
at = run("props", {"pp_stat": "fow"})
ok(at, "props faceoff wins")
cols = list(at.dataframe[-1].value.columns) if len(at.dataframe) else []
print("   props fow columns", cols[:14])
assert any(str(x).startswith("o") and str(x).endswith("FOW") for x in cols)
at = run("props", {"pp_stat": "pts"})
cols = list(at.dataframe[-1].value.columns)
assert not any(str(x).endswith("+") for x in cols), cols
ok(at, "props oX.5 labels")
at = run("props", {"pp_stat": "pts", "prob_view": "True odds"})
ok(at, "props true odds toggle")

# Lineups: save changes via overrides file, then undo one through the Changes tab
pl = T["rosters"]
ov = {"teams": {away: {"scratch": [], "add": [], "pos": {}}}}
at = run("lineups")
side = at.session_state[f"lu_side_{day}_{home}_{away}"] if f"lu_side_{day}_{home}_{away}" in at.session_state else away
c = PJ.Context(T, day)
lu = c.lineup(side, {})
r0, r1 = lu["runners"][0], lu["runners"][1]
outsider = int(pl[(pl.team != side) & (pl.pos != "G")].player.dropna().iloc[0])
ov = {"teams": {side: {"scratch": [int(r0)], "add": [outsider], "pos": {str(r1): "D"}, "att": 0.8, "def": -0.5}},
      "players": {str(r1): {"sog": 9.0}}}
Path(os.environ["NLL_OVERRIDES_FILE"]).write_text(json.dumps(ov))
at = run("lineups")
ok(at, "lineups with changes")
undo = [b for b in at.button if b.key and b.key.startswith(f"lu_undo_{side}_")]
print("   changes listed:", len(undo))
assert len(undo) >= 5
undo[0].click()
at = run("lineups", at=at)
ok(at, "lineups undo")
after = json.loads(Path(os.environ["NLL_OVERRIDES_FILE"]).read_text())
assert outsider not in after["teams"][side].get("add", []), after
inj = [b for b in at.button if b.key and b.key.startswith(f"lu_inj_{side}_")]
assert inj
if not inj[0].disabled:
    inj[0].click()
    at = run("lineups", at=at)
    ok(at, "make injured inactive")
# team strength (absolute) form
nums = [n for n in at.number_input if n.key and n.key.startswith("ts_gf_game_")]
assert nums, "team strength inputs"
nums[0].set_value(round(nums[0].value + 1.0, 2))
fb = [b for b in at.button if "Save team strength" in str(b.label)]
fb[0].click() if fb else None
at = run("lineups", at=at)
ok(at, "team strength save")
after = json.loads(Path(os.environ["NLL_OVERRIDES_FILE"]).read_text())
print("   stored att", after["teams"][side].get("att"))
assert abs(after["teams"][side].get("att", 0) - 1.8) < 0.05

# legacy att/def deltas still apply and display as absolute
at = run("game", {"game_tab": "Edit lineup"})
ok(at, "game edit lineup with overrides")

# Trends tabs
for tab in ["Overview", "Hot & cold", "Streaks", "Hit rates", "Matchups", "Milestones", "Team form"]:
    at = run("trends", {"trends_tab": tab})
    ok(at, f"trends {tab}")
at = run("trends", {"trends_tab": "Hit rates", "tr_hstat": "Faceoff wins"})
ok(at, "trends hit rates faceoffs")

# Season: as-of + overrides toggle, depth, goalie split, all changes
Path(os.environ["NLL_OVERRIDES_FILE"]).write_text(json.dumps({"season": {"team": {"TOR": {"att": 0.5}},
                                                                         "starts": {}}, **ov}))
sched = T["schedule"]
past = sorted({str(d)[:10] for d in sched[(sched.season == 2027) & (sched.status == "COMP")].date})
at = run("standings")
ok(at, "standings")
assert any(t.label == "Apply season overrides" for t in at.sidebar.toggle)
at = run("standings", {"se_use_ov": False})
ok(at, "standings overrides off")
if past:
    at = run("standings", {"se_asof": past[0]})
    ok(at, f"standings as of {past[0]}")
at = run("playoffs")
ok(at, "playoffs bracket + matrix")
assert "Most likely bracket" in " ".join(str(m.value) for m in at.markdown)
at = run("teams", {"tm_team": "TOR"})
ok(at, "teams TOR")
dep = [b for b in at.button if "Save depth chart" in str(b.label)]
dep[0].click()
at = run("teams", at=at)
ok(at, "teams save depth chart")
o = json.loads(Path(os.environ["NLL_OVERRIDES_FILE"]).read_text())
assert "TOR" in o["season"]["depth"], o.get("season")
gs = [b for b in at.button if "Save goalie split" in str(b.label)]
gs[0].click()
at = run("teams", at=at)
ok(at, "teams save goalie split")
und = [b for b in at.button if b.key and b.key.startswith("sov_undo_")]
print("   season changes:", len(und))
und[0].click()
at = run("teams", at=at)
ok(at, "teams undo season change")
at = run("season")
ok(at, "player totals with depth/starts")

# Player page prop lines
at = run("player")
ok(at, "player page")
assert "Prop lines and hit rates" in " ".join(str(m.value) for m in at.markdown)

# History prop grading (frozen + backtest)
at = run("history")
ok(at, "history")
Path(os.environ["NLL_OVERRIDES_FILE"]).unlink(missing_ok=True)
shutil.rmtree(HIST, ignore_errors=True)
print("\nFAILURES", len(FAIL))
for f in FAIL:
    print(" ", f)
sys.exit(1 if FAIL else 0)
