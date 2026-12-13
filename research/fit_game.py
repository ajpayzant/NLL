"""Fit the game-model blend on walk-forward features (leave-one-season-out), report accuracy."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
f = pd.read_parquet("data/cache/bt_features.parquet")
f = f[~f.playoffs].copy()
# team-side rows: expected goals for side X vs opponent
rows = []
for s, o in [("h", "a"), ("a", "h")]:
    d = pd.DataFrame(dict(game_id=f.game_id, season=f.season, home=(s == "h") * 1.0, y=f.hg if s == "h" else f.ag,
                          score=f.s_h if s == "h" else f.s_a, env=f.env,
                          lsog=f[f"{s}_sog"], lg=f[f"{s}_g"], la=f[f"{s}_a"],
                          osv=f[f"{o}_sv"], lgsv=f.lg_sv, osaf=f[f"{o}_saf"]))
    rows.append(d)
d = pd.concat(rows, ignore_index=True)
# lineup-based xG: lineup goal rate scaled to environment, x opponent goalie (1-sv)/(1-lg), x opp shots-allowed factor
d["lin"] = d.lg / d.groupby("season").lg.transform("mean") * d.env
d["gk"] = (1 - d.osv) / (1 - d.lgsv)
d["lin_xg"] = d.lin * d.gk * d.osaf
d["lin_xg2"] = d.lin * d.gk
def cv(cols, log=False):
    pred = pd.Series(index=d.index, dtype=float)
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        X = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols]); b = np.linalg.lstsq(X, tr.y, rcond=None)[0]
        pred[te.index] = np.column_stack([np.ones(len(te))] + [te[c] for c in cols]) @ b
    full = np.linalg.lstsq(np.column_stack([np.ones(len(d))] + [d[c] for c in cols]), d.y, rcond=None)[0]
    d["_p"] = pred
    g = d.pivot_table(index="game_id", columns="home", values=["_p", "y"])
    pm = g["_p"][1.0] - g["_p"][0.0]; ym = g["y"][1.0] - g["y"][0.0]; pt = g["_p"][1.0] + g["_p"][0.0]; yt = g["y"][1.0] + g["y"][0.0]
    return dict(team_mae=round((d.y - pred).abs().mean(), 3), corr_m=round(np.corrcoef(pm, ym)[0, 1], 3), mae_m=round((ym - pm).abs().mean(), 3),
                corr_t=round(np.corrcoef(pt, yt)[0, 1], 3), mae_t=round((yt - pt).abs().mean(), 3), coef=np.round(full, 3).tolist())
print("n team-games", len(d))
for cols in [["env"], ["score"], ["lin_xg"], ["lin_xg2"], ["score", "lin_xg"], ["score", "lin_xg", "home"], ["score", "lin", "gk", "osaf", "home"]]:
    print(cols, cv(cols))

# ---- multiplicative Poisson GLM: log mu = b0 + b1 log(score) + b2 log(lin) + b3 log(gk) + b4 log(osaf) + b5 home
def pois(X, y, it=50):
    b = np.zeros(X.shape[1]); b[0] = np.log(y.mean())
    for _ in range(it):
        mu = np.exp(X @ b); W = mu
        z = X @ b + (y - mu) / mu
        b = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (W * z))
    return b
d["l_score"] = np.log(d.score.clip(4)); d["l_lin"] = np.log(d.lin); d["l_gk"] = np.log(d.gk); d["l_saf"] = np.log(d.osaf); d["l_env"] = np.log(d.env)
def cvp(cols):
    pred = pd.Series(index=d.index, dtype=float)
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        b = pois(np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols]), tr.y.to_numpy(float))
        pred[te.index] = np.exp(np.column_stack([np.ones(len(te))] + [te[c] for c in cols]) @ b)
    b = pois(np.column_stack([np.ones(len(d))] + [d[c] for c in cols]), d.y.to_numpy(float))
    d["_p"] = pred
    g = d.pivot_table(index="game_id", columns="home", values=["_p", "y"])
    pm = g["_p"][1.0] - g["_p"][0.0]; ym = g["y"][1.0] - g["y"][0.0]; pt = g["_p"][1.0] + g["_p"][0.0]; yt = g["y"][1.0] + g["y"][0.0]
    ll = (d.y * np.log(pred) - pred).mean()
    return dict(corr_m=round(np.corrcoef(pm, ym)[0, 1], 3), mae_m=round((ym - pm).abs().mean(), 3), corr_t=round(np.corrcoef(pt, yt)[0, 1], 3),
                mae_t=round((yt - pt).abs().mean(), 3), pois_ll=round(ll, 4), coef=np.round(b, 3).tolist())
print("--- Poisson GLM (log)")
for cols in [["l_score"], ["l_score", "l_lin", "l_gk", "l_saf", "home"], ["l_score", "l_lin", "l_gk", "home"], ["l_env", "l_score", "l_lin", "l_gk", "l_saf", "home"]]:
    print(cols, cvp(cols))
