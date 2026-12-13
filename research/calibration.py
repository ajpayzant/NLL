"""Out-of-sample calibration of win prob, totals and props using the fitted model (leave-one-season-out preds)."""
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
C = M.coef()
res = []
for tb in [0.0, 0.2, 0.33, 0.5]:
    C2 = {**C, "tie_boost": tb}
    rows = []
    for gid, r in g.iterrows():
        S = M.game_summary(r[("p", 1.0)], r[("p", 0.0)], C2)
        yh, ya = r[("y", 1.0)], r[("y", 0.0)]
        rows.append((S["p_home"], S["p_ot"], yh > ya, S["exp_total"], yh + ya, sum(v for k, v in S["total_dist"].items() if k > 21.5)))
    x = pd.DataFrame(rows, columns=["p", "pot", "hw", "et", "t", "o215"])
    ff = f.set_index("game_id").loc[g.index]
    res.append((tb, round(x.pot.mean(), 3), round(ff.ot.mean(), 3)))
    if tb == 0.33:
        x["bin"] = pd.cut(x.p, [0, .35, .45, .5, .55, .65, 1])
        print(x.groupby("bin", observed=True).agg(n=("p", "size"), pred=("p", "mean"), act=("hw", "mean")).round(3))
        print("over 21.5 pred", round(x.o215.mean(), 3), "act", round((x.t > 21.5).mean(), 3), "| total mean pred", round(x.et.mean(), 2), "act", round(x.t.mean(), 2))
print("tie_boost, pred OT, actual OT:", res)
