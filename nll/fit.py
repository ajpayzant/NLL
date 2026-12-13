"""Fit the game model on walk-forward backtest features and write data/lake/model_coef.json + backtest_summary.parquet.

    python -m nll.fit            # uses data/cache/bt_features.parquet (python -m nll.backtest builds it)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import CACHE, LAKE


def design(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, o in [("h", "a"), ("a", "h")]:
        rows.append(pd.DataFrame(dict(game_id=f.game_id, season=f.season, home=(s == "h") * 1.0, y=(f.hg if s == "h" else f.ag),
                                      score=f.s_h if s == "h" else f.s_a, lg=f[f"{s}_g"], env=f.env, osv=f[f"{o}_sv"],
                                      lgsv=f.lg_sv, osaf=f[f"{o}_saf"])))
    d = pd.concat(rows, ignore_index=True)
    d["lin"] = d.lg / d.groupby("season").lg.transform("mean") * d.env
    return d


def X(d):
    return np.column_stack([np.ones(len(d)), np.log(d.score.clip(4)), np.log(d.lin.clip(3)), np.log((1 - d.osv) / (1 - d.lgsv)),
                            np.log(d.osaf), d.home])


def pois(Xm, y, ridge=1e-6):
    b = np.zeros(Xm.shape[1]); b[0] = np.log(y.mean())
    for _ in range(50):
        mu = np.exp(Xm @ b); z = Xm @ b + (y - mu) / mu
        b = np.linalg.solve(Xm.T @ (Xm * mu[:, None]) + ridge * np.eye(len(b)), Xm.T @ (mu * z))
    return b


def main():
    f = pd.read_parquet(CACHE / "bt_features.parquet")
    reg = f[~f.playoffs]
    d = design(reg)
    pred = pd.Series(index=d.index, dtype=float)
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        pred[te.index] = np.exp(X(te) @ pois(X(tr), tr.y.to_numpy(float)))
    b = pois(X(d), d.y.to_numpy(float))
    d["p"] = pred
    g = d.pivot_table(index=["game_id", "season"], columns="home", values=["p", "y", "score"]).reset_index()
    ph, pa, yh, ya = g["p"][1.0], g["p"][0.0], g["y"][1.0], g["y"][0.0]
    sh, sa = g["score"][1.0], g["score"][0.0]
    from scipy.stats import skellam
    pwin = 1 - skellam.cdf(0, ph, pa) + 0.5 * skellam.pmf(0, ph, pa)
    pwin_s = 1 - skellam.cdf(0, sh, sa) + 0.5 * skellam.pmf(0, sh, sa)
    hw = (yh > ya).astype(float)
    rows = []
    for name, m, t, pw in [("Scores-only team ratings", sh - sa, sh + sa, pwin_s), ("Full model", ph - pa, ph + pa, pwin)]:
        rows.append({"Model": name, "Games": len(g), "Margin corr": round(np.corrcoef(m, yh - ya)[0, 1], 3),
                     "Margin MAE": round(np.abs((yh - ya) - m).mean(), 2), "Total corr": round(np.corrcoef(t, yh + ya)[0, 1], 3),
                     "Total MAE": round(np.abs((yh + ya) - t).mean(), 2), "Winner %": round(100 * ((m > 0) == (yh > ya)).mean(), 1),
                     "Brier": round(((pw - hw) ** 2).mean(), 4)})
    by = []
    for s, x in g.assign(m=ph - pa, ym=yh - ya, t=ph + pa, yt=yh + ya).groupby("season"):
        by.append({"Model": f"Full model {s - 1}-{str(s)[2:]}", "Games": len(x), "Margin corr": round(np.corrcoef(x.m, x.ym)[0, 1], 3),
                   "Margin MAE": round((x.ym - x.m).abs().mean(), 2), "Total corr": round(np.corrcoef(x.t, x.yt)[0, 1], 3),
                   "Total MAE": round((x.yt - x.t).abs().mean(), 2), "Winner %": round(100 * ((x.m > 0) == (x.ym > 0)).mean(), 1)})
    pd.DataFrame(rows + by).to_parquet(LAKE / "backtest_summary.parquet")
    C = {"b": [round(float(v), 4) for v in b], "tie_boost": 0.5}   # tie_boost: research/calibration.py (OT 11.5% vs 11.2% actual)
    (LAKE / "model_coef.json").write_text(json.dumps(C, indent=1))
    print(pd.DataFrame(rows + by).to_string(index=False))
    print("coef", C)


if __name__ == "__main__":
    main()
