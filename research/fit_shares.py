"""Fit share sharpening (share^gamma renormalised) and Dirichlet-style overdispersion for goals/assists/shots, given actual team totals.
Metric: binomial/beta-binomial log-likelihood + top-decile tail calibration."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import binom, betabinom
p = pd.read_parquet("data/cache/bt_players.parquet"); p = p[p.season >= 2019].dropna(subset=["r_g"]).copy()
for c in ["g", "a", "sog"]: p[c] = p[c].fillna(0)
def run(st, r, gamma, conc):
    x = p.copy(); x["w"] = x[r].clip(1e-4) ** gamma
    x["sh"] = x.w / x.groupby(["game_id", "team"]).w.transform("sum"); x["T"] = x.groupby(["game_id", "team"])[st].transform("sum").astype(int)
    sh = x.sh.clip(1e-5, 0.999)
    if conc is None: ll = binom.logpmf(x[st].astype(int), x["T"], sh); pr = lambda L: binom.sf(L - 1, x["T"], sh)
    else: a, b = sh * conc, (1 - sh) * conc; ll = betabinom.logpmf(x[st].astype(int), x["T"], a, b); pr = lambda L: betabinom.sf(L - 1, x["T"], a, b)
    ft = x.pos.isin(["F", "T"]).to_numpy()
    L = {"g": 4, "a": 5, "sog": 12}[st]; q = pr(L)[ft]; y = (x[st].to_numpy()[ft] >= L); top = q >= np.quantile(q, 0.9)
    return round(ll.mean(), 4), f"{L}+ all {q.mean():.3f}/{y.mean():.3f} top {q[top].mean():.3f}/{y[top].mean():.3f}"
for st, r in [("g", "r_g"), ("a", "r_a"), ("sog", "r_sog")]:
    for gamma in [1.0, 1.15, 1.3]:
        for conc in [None, 60, 25]:
            print(st, gamma, conc, *run(st, r, gamma, conc), flush=True)
