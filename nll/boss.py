"""BOSS Tool export: one JSON per game with every player prop priced off the model's simulations.
Same file format as the PLL tool's export (schema 3): for every player and stat the balanced O/U line, the X+
milestone ladder and `ge_probs` - the TRUE P(X >= k) for k = 1..K - plus moneyline, spread and total. The `fair_prob`
fields are the raw model (true) probabilities; quoted odds add the hold, clamped to 2-98%. Markets resting on fewer than
MIN_SIM_SUPPORT simulations on either side are exported with offerable=false.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np

SCHEMA_VERSION = 3
STATS: Dict[str, str] = {
    "goals": "Goals", "assists": "Assists", "points": "Points", "shots_on_goal": "Shots on Goal",
    "loose_balls": "Loose Balls", "caused_turnovers": "Caused Turnovers", "turnovers": "Turnovers",
    "penalty_minutes": "Penalty Minutes", "faceoffs_won": "Faceoff Wins", "saves": "Saves", "goals_against": "Goals Against",
}
NLL_KEY = {"goals": "g", "assists": "a", "points": "pts", "shots_on_goal": "sog", "loose_balls": "lb",
           "caused_turnovers": "cto", "turnovers": "to", "penalty_minutes": "pim", "faceoffs_won": "fow",
           "saves": "sv", "goals_against": "ga"}
MIN_MEAN = 0.05
MIN_SIM_SUPPORT = 50
MIN_PRICE_PROB = 0.02
FO_MIN = 3.0          # draws taken per game to export a faceoff market


def ladder(a: np.ndarray, max_k: int) -> list[float]:
    a = np.asarray(a, dtype=float)
    return [float(np.count_nonzero(a >= k) / a.size) for k in range(1, max_k + 1)] if a.size else [0.0] * max_k


def ladder_len(a: np.ndarray, floor: int = 3) -> int:
    return max(floor, int(np.max(a)) if len(a) else floor)


def balanced_line(lad) -> float:
    best, best_d = 0.5, 2.0
    for k in range(len(lad)):
        d = abs(lad[k] - 0.5)
        if d < best_d:
            best, best_d = k + 0.5, d
    return best


def p_over(lad, line: float):
    k = int(math.floor(line))
    if k < 0:
        return 1.0
    return float(lad[k]) if k < len(lad) else None


def offerable(p: float, n: int) -> tuple[bool, str]:
    if n <= 0:
        return False, "no simulated distribution"
    over = int(round(p * n))
    if over < MIN_SIM_SUPPORT:
        return False, f"thin over tail ({over} of {n} sims)"
    if n - over < MIN_SIM_SUPPORT:
        return False, f"thin under tail ({n - over} of {n} sims)"
    return True, ""


def with_hold(p: float, hold: float) -> tuple[float, float]:
    p = min(max(p, MIN_PRICE_PROB), 1 - MIN_PRICE_PROB)
    return p * (1 + hold), (1 - p) * (1 + hold)


def american(p: float) -> str:
    p = min(max(float(p), 0.001), 0.999)
    if p > 0.5:
        v = int(round(p / (1 - p) * 100))
        return "+100" if v <= 100 else f"-{v}"
    return f"+{int(round((1 - p) / p * 100))}"


def _stat_block(dist: np.ndarray, hold: float) -> Dict[str, Any]:
    n = int(len(dist))
    lad = ladder(dist, ladder_len(dist))
    line = balanced_line(lad)
    po = p_over(lad, line)
    ok, why = offerable(po, n)
    o, u = with_hold(po, hold)
    ms = []
    for k, p in enumerate(lad, start=1):
        k_ok, k_why = offerable(p, n)
        y, no = with_hold(p, hold)
        ms.append({"threshold": k, "label": f"{k}+", "fair_prob": round(p, 5), "yes_odds": american(y),
                   "no_odds": american(no), "offerable": k_ok, "suppress_reason": k_why})
    return {"proj": round(float(np.mean(dist)), 3), "n_sims": n, "ge_probs": [round(p, 5) for p in lad],
            "ou": {"line": line, "fair_over_prob": round(po, 5), "over_odds": american(o), "under_odds": american(u),
                   "offerable": ok, "suppress_reason": why},
            "milestones": ms}


def build(D: dict, players, home: str, away: str, date: str, hold: float = 0.045, game_meta: dict | None = None) -> dict:
    """D: project.compact_draws output; players: the projection's player table (means, names, positions)."""
    from .sgp import _stat
    P = players.set_index("player")
    out = []
    for pid, r in P.iterrows():
        goalie = r.Pos == "G"
        stats = {}
        for s, k in NLL_KEY.items():
            if goalie != (k in ("sv", "ga")):
                continue
            if k == "fow" and not (r.get("foa", 0) or 0) >= FO_MIN:
                continue
            try:
                d = _stat(D, int(pid), k)
            except (ValueError, KeyError):
                continue
            if d.mean() < MIN_MEAN:
                continue
            stats[s] = _stat_block(d, hold)
        if stats:
            out.append({"player_id": str(int(pid)), "full_name": r.Player, "team_id": r.Team, "position": r.Pos,
                        "stats": stats})
    out.sort(key=lambda x: (x["team_id"] != home, x["full_name"]))
    h, a = D["sh"].astype(float), D["sa"].astype(float)
    margin, total = float((h - a).mean()), float((h + a).mean())
    spread = float(np.floor(-margin) + 0.5)
    total_line = float(np.floor(total) + 0.5)

    def two_way(p):
        y, n = with_hold(p, hold)
        return {"fair_prob": round(p, 5), "yes_odds": american(y), "no_odds": american(n)}
    game = {"proj_home": round(float(h.mean()), 2), "proj_away": round(float(a.mean()), 2), "proj_total": round(total, 2),
            "proj_margin": round(margin, 2), "moneyline_home": two_way(float(np.mean(h > a))),
            "spread": {"home_line": spread, **two_way(float(np.mean(h - a + spread > 0)))},
            "total": {"line": total_line, **two_way(float(np.mean(h + a > total_line)))}}
    meta = {"schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "home_team": home, "away_team": away, "game_date": date, "hold_pct": hold, "hold_by_stat": {},
            "stat_labels": STATS, "n_sims": int(len(h)), "league": "NLL"}
    meta.update(game_meta or {})
    return {"meta": meta, "game": game, "players": out}


def to_json(*a, **kw) -> str:
    return json.dumps(build(*a, **kw), indent=2)


def filename(home: str, away: str, date: str) -> str:
    return f"boss_{away}_at_{home}_{date}.json"
