"""Prop allocation check: given ACTUAL team goals/shots, is the share-based split calibrated? And with projected team goals?"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import poisson, binom
p = pd.read_parquet("data/cache/bt_players.parquet"); f = pd.read_parquet("data/cache/bt_features.parquet")
p = p[p.season >= 2019].dropna(subset=["r_g"]).copy()
for c in ["g", "a", "sog"]: p[c] = p[c].fillna(0)
tot = p.groupby(["game_id", "team"]).agg(G=("g", "sum"), A=("a", "sum"), S=("sog", "sum"), rg=("r_g", "sum"), ra=("r_a", "sum"), rs=("r_sog", "sum")).reset_index()
p = p.merge(tot, on=["game_id", "team"])
p["sh_g"] = p.r_g / p.rg; p["sh_a"] = p.r_a / p.ra; p["sh_s"] = p.r_sog / p.rs
# (1) conditional on actual team totals: binomial split
for st, sh, T in [("g", "sh_g", "G"), ("a", "sh_a", "A"), ("sog", "sh_s", "S")]:
    mu = p[sh] * p[T]
    print(st, "given actual team total: pred mean", round(mu.mean(), 3), "act", round(p[st].mean(), 3), "corr", round(np.corrcoef(mu, p[st])[0, 1], 3))
    x = p[p.pos.isin(["F", "T"])]
    for line in {"g": [3, 4], "a": [4, 5], "sog": [10, 12]}[st]:
        pr = binom.sf(line - 1, x[T].astype(int), x[sh].clip(0, 1)); top = pr >= np.quantile(pr, 0.9)
        print(f"   {line}+ all {pr.mean():.3f}/{(x[st]>=line).mean():.3f}  top10% {pr[top].mean():.3f}/{(x[st][top]>=line).mean():.3f}")
# (2) unconditional: rate only (what the old research did) vs share x projected team total
x = p[p.pos.isin(["F", "T"])]
for st, r in [("g", "r_g"), ("a", "r_a"), ("sog", "r_sog")]:
    print(st, "rate-only corr", round(np.corrcoef(x[r], x[st])[0, 1], 3))
