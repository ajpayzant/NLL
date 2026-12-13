"""Tune rating hyper-parameters with the log-Poisson game model (leave-one-season-out). Seasons 2019-2027."""
import sys; sys.path.insert(0, ".")
import itertools, numpy as np, pandas as pd
from nll import ratings as R, backtest as B
exec(open("research/fit_game.py").read().split("d = pd.concat(rows")[0].split("f = pd.read_parquet")[0])
def evaluate(P):
    f, _ = B.build(2019, 2027, P)
    f = f[~f.playoffs]
    rows = []
    for s, o in [("h", "a"), ("a", "h")]:
        rows.append(pd.DataFrame(dict(game_id=f.game_id, season=f.season, home=(s == "h") * 1.0, y=f.hg if s == "h" else f.ag,
            score=f.s_h if s == "h" else f.s_a, lg=f[f"{s}_g"], env=f.env, osv=f[f"{o}_sv"], lgsv=f.lg_sv, osaf=f[f"{o}_saf"])))
    d = pd.concat(rows, ignore_index=True)
    d["lin"] = d.lg / d.groupby("season").lg.transform("mean") * d.env
    X = lambda x: np.column_stack([np.ones(len(x)), np.log(x.score.clip(4)), np.log(x.lin), np.log((1 - x.osv) / (1 - x.lgsv)), np.log(x.osaf), x.home])
    def pois(Xm, y):
        b = np.zeros(Xm.shape[1]); b[0] = np.log(y.mean())
        for _ in range(40):
            mu = np.exp(Xm @ b); z = Xm @ b + (y - mu) / mu
            b = np.linalg.solve(Xm.T @ (Xm * mu[:, None]) + 1e-6 * np.eye(len(b)), Xm.T @ (mu * z))
        return b
    pred = pd.Series(index=d.index, dtype=float)
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        pred[te.index] = np.exp(X(te) @ pois(X(tr), tr.y.to_numpy(float)))
    d["_p"] = pred
    g = d.pivot_table(index="game_id", columns="home", values=["_p", "y"])
    pm = g["_p"][1.0] - g["_p"][0.0]; ym = g["y"][1.0] - g["y"][0.0]; pt = g["_p"][1.0] + g["_p"][0.0]; yt = g["y"][1.0] + g["y"][0.0]
    return round(np.corrcoef(pm, ym)[0, 1], 4), round(np.corrcoef(pt, yt)[0, 1], 4), round((d.y * np.log(pred) - pred).mean(), 4)
base = dict(half_life=365, k_shp=120, k_sv=700, k_def=12, team_half_life=730)
print("base", evaluate(R.Params()), flush=True)
for k, vals in dict(half_life=[200, 600], k_shp=[60, 250], k_sv=[350, 1400], k_def=[5, 30], team_half_life=[365, 1200]).items():
    for v in vals:
        print(k, v, evaluate(R.Params(**{k: v})), flush=True)
