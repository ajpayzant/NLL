"""Out-of-sample calibration (leave-one-season-out predictions): win prob bins, totals, overtime rate."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from nll import fit as F, model as M
f = pd.read_parquet("data/cache/bt_features.parquet"); f = f[~f.playoffs]
d = F.design(f); pred = pd.Series(index=d.index, dtype=float)
for s in sorted(d.season.unique()):
    tr, te = d[d.season != s], d[d.season == s]
    pred[te.index] = np.exp(F.X(te) @ F.pois(F.X(tr), tr.y.to_numpy(float)))
d["p"] = pred
g = d.pivot_table(index="game_id", columns="home", values=["p", "y"])
C = M.coef(); rng = np.random.default_rng(0)
rows = []
for gid, r in g.iterrows():
    sh, sa, rh, ra, ot = M.sim_scores(r[("p", 1.0)], r[("p", 0.0)], 4000, rng, C)
    mk = M.markets(sh, sa, ot, rh, ra)
    rows.append((mk["p_home"], mk["p_ot"], r[("y", 1.0)] > r[("y", 0.0)], mk["exp_total"], r[("y", 1.0)] + r[("y", 0.0)]))
x = pd.DataFrame(rows, columns=["p", "pot", "hw", "et", "t"])
x["bin"] = pd.cut(x.p, [0, .35, .45, .5, .55, .65, 1])
print(x.groupby("bin", observed=True).agg(n=("p", "size"), pred=("p", "mean"), act=("hw", "mean")).round(3))
ff = f.set_index("game_id").loc[g.index]
print("OT pred", round(x.pot.mean(), 3), "act", round(ff.ot.mean(), 3), "| total pred", round(x.et.mean(), 2), "act", round(x.t.mean(), 2))
