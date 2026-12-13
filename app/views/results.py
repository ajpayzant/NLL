import numpy as np
import pandas as pd
import streamlit as st

from common import header, lake, pct

header("Results & Grading", "Live grading of the projections frozen before each game, plus the walk-forward backtest the "
       "model was fitted on (every game predicted only from data before it).")
g = lake("graded_games")
tab1, tab2 = st.tabs(["This season (frozen pre-game)", "Backtest 2019-2026"])
with tab1:
    if not len(g):
        st.info("No graded games yet: projections are frozen up to 30 hours before each game and graded after it.")
    else:
        g = g.copy()
        g["margin"] = g.hg - g.ag; g["total"] = g.hg + g.ag; g["home_win"] = (g.hg > g.ag).astype(int)
        c = st.columns(4)
        c[0].metric("Games graded", len(g))
        c[1].metric("Winner picked", pct(((g.p_home > 0.5) == (g.home_win == 1)).mean()))
        c[2].metric("Brier (win prob)", f"{((g.p_home - g.home_win) ** 2).mean():.3f}", help="0.25 = coin flip; lower is better")
        c[3].metric("Total MAE", f"{(g.total - g.exp_total).abs().mean():.2f}")
        st.dataframe(pd.DataFrame({"Date": pd.to_datetime(g.date).dt.strftime("%b %d"), "Game": g.away + " @ " + g.home,
                                   "Proj": g.xg_away.round(1).astype(str) + " – " + g.xg_home.round(1).astype(str),
                                   "Final": g.ag.astype(str) + " – " + g.hg.astype(str) + np.where(g.ot, " OT", ""),
                                   "Home win prob": g.p_home.map(pct), "Proj total": g.exp_total.round(1), "Total": g.total}),
                     hide_index=True, width="stretch")
        p = lake("graded_props")
        if len(p):
            sk = p[p.pos != "G"].dropna(subset=["pts"])
            st.subheader("Player props")
            rows = []
            for s, lines in [("pts", [3, 5, 7]), ("g", [2, 3, 4]), ("a", [3, 4, 5]), ("sog", [5, 8, 10])]:
                for L in lines:
                    col = f"{s}_o{L - 0.5:g}"
                    if col in sk:
                        rows.append({"Prop": f"{s.upper()} {L}+", "Projected": pct(sk[col].mean()), "Actual": pct((sk[s] >= L).mean()), "n": len(sk)})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
with tab2:
    bt = lake("backtest_summary")
    if len(bt):
        st.dataframe(bt, hide_index=True, width="stretch")
    st.markdown("""
**How good can NLL game lines get?** Real differences between teams are small (true team-strength SD about 1.5 goals) against
about 4.5 goals of game-to-game randomness, so even a perfect model's margin projection correlates with the actual margin only
about 0.33. Scores alone reach 0.26; this model (scores + dressed lineup + starting goalie + team defence) reaches about 0.30.
Player props are far more predictable: projected vs actual points correlate 0.73 and shots 0.83.
""")
