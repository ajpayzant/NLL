"""Game page tabs: Quarters & goal scorer, Same-game parlay, Correlations, Line history, BOSS export.
All prices are TRUE odds (no margin) from the game's simulations; every over/under is a half-point line (oX.5)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

import core as C
import ui
from core import LONG, SHORT, american, esc, pct_cols, team_name
from nll import grading as GR
from nll import sgp as SGP

PROP_STATS = ["pts", "g", "a", "sog", "lb", "cto", "to", "pim", "fow"]
PERIODS = ["Q1", "Q2", "Q3", "Q4", "1st half", "2nd half"]


def _odds(p: float) -> str:
    return american(p) if p is not None and np.isfinite(p) and 0 < p < 1 else "—"


def _prob(p: float) -> str:
    return f"{p:.1%}" if p is not None and np.isfinite(p) else "—"


# ---------------------------------------------------------------- quarters, halves, goal scorer
def periods_tab(pr: dict):
    pm = pr.get("periods")
    if not pm:
        st.info("Quarter markets need a fresh projection.")
        return
    home, away = pr["home"], pr["away"]
    rows = []
    for lab in PERIODS:
        m = pm[lab]
        fav, dog = (home, away) if m["fav_home"] else (away, home)
        rows.append({"Market": lab, "Proj": f"{m['exp_away']:.1f} – {m['exp_home']:.1f}",
                     f"{away} win": m["p_away"], "Tie": m["p_tie"], f"{home} win": m["p_home"],
                     "Spread": f"{fav} -{m['spread']:g}", "Fav covers": m["p_fav_cover"], "Dog covers": 1 - m["p_fav_cover"],
                     "Total": f"o{m['total']:g}", "Over": m["p_over"], "Under": 1 - m["p_over"]})
    t = pd.DataFrame(rows)
    pc = [f"{away} win", "Tie", f"{home} win", "Fav covers", "Dog covers", "Over", "Under"]
    t, cfg = pct_cols(t, pc)
    cfg["Market"] = st.column_config.TextColumn(pinned=True, width=80)
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Regulation only (overtime is not part of Q4 or the 2nd half), so quarters and halves are 3-way with a "
               "tie. Goals are split over the quarters by their historical share (Q1 24.0%, Q2 27.0%, Q3 23.2%, Q4 25.7%).")
    with st.expander("Alternate quarter and half totals"):
        alt = []
        for lab in PERIODS:
            for line, p in pm[lab]["alt_tot"].items():
                alt.append({"Market": lab, "Line": f"o{line:g}", "Over": p, "Under": 1 - p})
        a = pd.DataFrame(alt)
        a, cfg = pct_cols(a, ["Over", "Under"])
        st.dataframe(a, hide_index=True, width="stretch", column_config=cfg, height=min(500, ui.fit_height(len(a))))
    c1, c2 = ui.flow(2, 360, key="ftscore")
    ft, lt = pm["first_team"], pm["last_team"]
    with c1:
        st.markdown("##### First team to score")
        t = pd.DataFrame({"Team": [team_name(away), team_name(home)], "Chance": [ft["away"], ft["home"]]})
        t, cfg = pct_cols(t, ["Chance"])
        st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    with c2:
        st.markdown("##### Last team to score (incl. OT)")
        t = pd.DataFrame({"Team": [team_name(away), team_name(home)], "Chance": [lt["away"], lt["home"]]})
        t, cfg = pct_cols(t, ["Chance"])
        st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    p = pr["players"]
    run = p[p.Pos != "G"].set_index("player")
    rows = []
    for pid in run.index:
        rows.append({"Team": run.Team[pid], "Pos": run.Pos[pid], "Player": run.Player[pid],
                     "First goal": pm["first_scorer"].get(int(pid), 0.0), "Last goal": pm["last_scorer"].get(int(pid), 0.0),
                     "Anytime (o0.5 G)": C.ge(run.g_lad[pid], 1)})
    t = pd.DataFrame(rows).sort_values("First goal", ascending=False)
    t = t[t["Anytime (o0.5 G)"] > 0.02]
    st.markdown("##### Goal scorer")
    t, cfg = pct_cols(t, ["First goal", "Last goal", "Anytime (o0.5 G)"])
    cfg["Player"] = st.column_config.TextColumn(pinned=True, width=160)
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=min(600, ui.fit_height(len(t))))
    st.caption("First goal scorer: the team that scores first, then the scorer drawn from that team's simulated goals. "
               "Last goal includes the overtime winner. No goal scorer = no first-goal winner (almost never).")


# ---------------------------------------------------------------- same-game parlay
def _leg_label(leg: dict, pr: dict, names: dict) -> str:
    side = lambda s: pr["home"] if s == "home" else pr["away"]  # noqa: E731
    t = leg["type"]
    if t == "moneyline":
        return f"{side(leg['side'])} moneyline"
    if t == "spread":
        return f"{side(leg['side'])} {leg['line']:+g}"
    if t == "total":
        return f"Game {leg['ou'][0]}{leg['line']:g}"
    if t == "team_total":
        return f"{side(leg['side'])} team total {leg['ou'][0]}{leg['line']:g}"
    if t == "period":
        if leg["market"] == "winner":
            return f"{leg['period']} {'tie' if leg['pick'] == 'tie' else side(leg['pick']) + ' win'}"
        if leg["market"] == "spread":
            return f"{leg['period']} {side(leg['side'])} {leg['line']:+g}"
        return f"{leg['period']} total {leg['ou'][0]}{leg['line']:g}"
    if t == "first_team":
        return f"{side(leg['side'])} score first"
    if t == "prop":
        return f"{names.get(leg['player'], leg['player'])} {leg['ou'][0]}{leg['line']:g} {SHORT[leg['stat']]}"
    if t == "first_scorer":
        return f"{names.get(leg['player'], leg['player'])} first goal"
    if t == "last_scorer":
        return f"{names.get(leg['player'], leg['player'])} last goal"
    return str(leg)


def sgp_tab(D: dict, pr: dict, key: str):
    home, away = pr["home"], pr["away"]
    p = pr["players"]
    names = {int(a): b for a, b in zip(p.player, p.Player)}
    legs_key = f"sgp_legs_{key}"
    legs = st.session_state.setdefault(legs_key, [])
    kinds = ["Moneyline", "Spread", "Total", "Team total", "Quarter / half", "Player prop", "First team to score",
             "First goal scorer", "Last goal scorer"]
    st.markdown("##### Add a leg")
    kind = st.selectbox("Market", kinds, key=f"sgp_kind_{key}")
    sides = {"away": team_name(away), "home": team_name(home)}
    leg = None
    c1, c2, c3 = st.columns([1.4, 1, 1])
    mk = pr["markets"]
    if kind == "Moneyline":
        s = c1.radio("Team", list(sides), format_func=sides.get, horizontal=True, key=f"sgp_ml_{key}")
        leg = {"type": "moneyline", "side": s}
    elif kind == "Spread":
        s = c1.radio("Team", list(sides), format_func=sides.get, horizontal=True, key=f"sgp_sp_{key}")
        fav = "home" if mk["fav_home"] else "away"
        d = -mk["spread"] if s == fav else mk["spread"]
        ln = c2.number_input("Line", -15.5, 15.5, float(d), 1.0, format="%.1f", key=f"sgp_spl_{key}_{s}")
        leg = {"type": "spread", "side": s, "line": float(np.floor(ln) + 0.5)}
    elif kind == "Total":
        ou = c1.radio("Side", ["over", "under"], horizontal=True, key=f"sgp_tou_{key}")
        ln = c2.number_input("Line", 0.5, 60.5, float(mk["total"]), 1.0, format="%.1f", key=f"sgp_tl_{key}")
        leg = {"type": "total", "ou": ou, "line": float(np.floor(ln) + 0.5)}
    elif kind == "Team total":
        s = c1.radio("Team", list(sides), format_func=sides.get, horizontal=True, key=f"sgp_tts_{key}")
        ou = c2.radio("Side", ["over", "under"], horizontal=True, key=f"sgp_ttou_{key}")
        mu = pr["mu_h"] if s == "home" else pr["mu_a"]
        ln = c3.number_input("Line", 0.5, 30.5, float(np.floor(mu) + 0.5), 1.0, format="%.1f", key=f"sgp_ttl_{key}_{s}")
        leg = {"type": "team_total", "side": s, "ou": ou, "line": float(np.floor(ln) + 0.5)}
    elif kind == "Quarter / half":
        per = c1.selectbox("Period", PERIODS, key=f"sgp_per_{key}")
        m = c2.selectbox("Bet", ["Winner (3-way)", "Spread", "Total"], key=f"sgp_perm_{key}")
        pm = pr["periods"][per]
        if m.startswith("Winner"):
            pick = c3.selectbox("Pick", ["away", "tie", "home"], format_func=lambda x: "Tie" if x == "tie" else sides[x],
                                key=f"sgp_perp_{key}")
            leg = {"type": "period", "period": per, "market": "winner", "pick": pick}
        elif m == "Spread":
            s = c3.selectbox("Team", list(sides), format_func=sides.get, key=f"sgp_pers_{key}")
            ln = st.number_input("Line", -8.5, 8.5, -pm["spread"] if (s == "home") == pm["fav_home"] else pm["spread"],
                                 1.0, format="%.1f", key=f"sgp_perl_{key}_{s}")
            leg = {"type": "period", "period": per, "market": "spread", "side": s, "line": float(np.floor(ln) + 0.5)}
        else:
            ou = c3.selectbox("Side", ["over", "under"], key=f"sgp_perou_{key}")
            ln = st.number_input("Line", 0.5, 30.5, float(pm["total"]), 1.0, format="%.1f", key=f"sgp_pertl_{key}")
            leg = {"type": "period", "period": per, "market": "total", "ou": ou, "line": float(np.floor(ln) + 0.5)}
    elif kind == "First team to score":
        s = c1.radio("Team", list(sides), format_func=sides.get, horizontal=True, key=f"sgp_ft_{key}")
        leg = {"type": "first_team", "side": s}
    else:
        allp = p.copy()
        allp["_o"] = allp.Pos.map(C.POS_ORDER).fillna(9)
        opts = list(allp.sort_values(["Team", "_o", "Player"]).player.astype(int))
        if kind != "Player prop":
            opts = [x for x in opts if allp.set_index("player").Pos.get(x) != "G"]
        lab = {x: f"{names.get(x)} · {allp.set_index('player').Team.get(x)} · {allp.set_index('player').Pos.get(x)}" for x in opts}
        who = c1.selectbox("Player", opts, format_func=lab.get, key=f"sgp_pl_{key}")
        if kind == "Player prop":
            goalie = allp.set_index("player").Pos.get(who) == "G"
            stats = ["sv", "ga"] if goalie else [s for s in PROP_STATS if s != "fow" or
                                                (allp.set_index("player").foa.get(who, 0) or 0) >= 1]
            stt = c2.selectbox("Stat", stats, format_func=lambda s: LONG[s], key=f"sgp_st_{key}")
            ou = c3.radio("Side", ["over", "under"], horizontal=True, key=f"sgp_pou_{key}")
            row = allp.set_index("player").loc[who]
            lad = row.get(f"{stt}_lad")
            lad = json.loads(lad) if isinstance(lad, str) else lad
            dflt = C.M.balanced_line(lad) if isinstance(lad, list) and lad else 0.5
            ln = st.number_input("Line (half-point)", 0.5, 80.5, float(dflt), 1.0, format="%.1f",
                                 key=f"sgp_pl_{key}_{who}_{stt}")
            leg = {"type": "prop", "player": int(who), "stat": stt, "ou": ou, "line": float(np.floor(ln) + 0.5)}
        else:
            leg = {"type": "first_scorer" if kind == "First goal scorer" else "last_scorer", "player": int(who)}
    if leg is not None:
        alone = float(SGP.leg_mask(D, leg).mean())
        a, b = st.columns([3, 1])
        a.caption(f"{_leg_label(leg, pr, names)} · true {_prob(alone)} · {_odds(alone)}")
        if b.button("Add leg", key=f"sgp_add_{key}", type="primary", icon=":material/add:", width="stretch"):
            if leg not in legs:
                legs.append(leg)
            st.rerun()
    st.markdown("##### Your parlay")
    if not legs:
        st.info("Add two or more legs to price a same-game parlay.")
        return
    res = SGP.price(D, legs)
    for i, (lg, pl) in enumerate(zip(legs, res["legs"])):
        a, b, c = st.columns([4, 1.6, 1])
        a.markdown(f"**{esc(_leg_label(lg, pr, names))}**")
        b.markdown(f"{_prob(pl)} · {_odds(pl)}")
        if c.button("Remove", key=f"sgp_rm_{key}_{i}", type="tertiary"):
            legs.pop(i)
            st.rerun()
    eff = res["effect"]
    kind_ = "green" if eff > 1.02 else ("amber" if eff < 0.98 else "")
    tiles = [("Parlay true odds", _odds(res["joint"]), f"{_prob(res['joint'])} · {res['hits']:,} of {res['n']:,} sims"),
             ("Legs priced alone", _odds(res["independent"]), f"product {_prob(res['independent'])}"),
             ("Correlation effect", f"×{eff:.2f}" if np.isfinite(eff) else "—",
              "legs help each other" if eff > 1.02 else ("legs work against each other" if eff < 0.98 else "about independent"))]
    st.html(ui.CSS + _TILE_CSS + '<div class="sg">' + "".join(
        f'<div class="k {kind_ if i == 2 else ""}"><div class="l">{esc(a)}</div><div class="v">{esc(b)}</div>'
        f'<div class="s">{esc(s)}</div></div>' for i, (a, b, s) in enumerate(tiles)) + "</div>")
    if st.button("Clear parlay", key=f"sgp_clear_{key}", icon=":material/delete_sweep:"):
        st.session_state[legs_key] = []
        st.rerun()
    st.caption("True probability that every leg wins in the same simulated game. Correlation effect = parlay ÷ product of "
               "the legs alone: above 1 the legs tend to land together (a scorer and his team's total), below 1 they "
               "pull apart. Thin parlays (under ~50 winning simulations) are noisy.")


_TILE_CSS = """<style>
.sg{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:8px 0}
.sg .k{border:1px solid var(--line);border-radius:10px;padding:9px 12px;background:var(--card)}
.sg .k .l{font-size:.68rem;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2)}
.sg .k .v{font-size:1.25rem;font-weight:700;color:var(--ink)}
.sg .k .s{font-size:.74rem;color:var(--ink2)}
.sg .k.green{border-color:var(--green-line);background:var(--green-bg)}
.sg .k.amber{border-color:var(--amber-line);background:var(--amber-bg)}
</style>"""


def corr_tab(D: dict, pr: dict, key: str):
    p = pr["players"]
    run = p[p.Pos != "G"]
    names = {int(a): b for a, b in zip(p.player, p.Player)}
    n = st.segmented_control("Players", [6, 10, 16], default=10, key=f"corr_n_{key}",
                             format_func=lambda x: f"Top {x}") or 10
    top = list(run.nlargest(n, "pts").player.astype(int))
    t = SGP.corr_table(D, top, names)
    st.markdown("##### Points against game outcomes")
    out = pd.DataFrame({"Player": t.Player, "Team": t.Team, "Proj PTS": t.pts, "Team wins": t.win, "Game total": t.total,
                        "Team goals": t.team_goals, "Opp goals": t.opp_goals})
    cc = {c: st.column_config.NumberColumn(format="%+.2f", width="small") for c in
          ["Team wins", "Game total", "Team goals", "Opp goals"]}
    cc["Proj PTS"] = st.column_config.NumberColumn(format="%.2f", width="small")
    cc["Player"] = st.column_config.TextColumn(pinned=True, width=150)
    st.dataframe(out, hide_index=True, width="stretch", column_config=cc)
    st.markdown("##### Player with player (points)")
    m = SGP.corr_matrix(D, top)
    lab = [f"{names.get(x)} ({D['team'][D['ids'].index(x)]})" for x in top]
    m.index, m.columns = lab, lab
    st.dataframe(m.round(2), width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%+.2f", width="small") for c in lab})
    st.caption("Correlation (−1 to +1) across the simulated games. Teammates share their team's goals: positive with "
               "the team total, often slightly negative with each other once the total is fixed. Opponents are close to "
               "zero. Positive pairs make a same-game parlay more likely than its legs alone suggest; negative pairs less.")


# ---------------------------------------------------------------- line history
def _diff(prev: pd.Series, cur: pd.Series, home: str, away: str) -> list[str]:
    nm = {**json.loads(prev.names), **json.loads(cur.names)}
    nm = {int(k): v for k, v in nm.items()}
    out = []
    for side, team in (("away", away), ("home", home)):
        a, b = set(json.loads(prev[f"{side}_ids"])), set(json.loads(cur[f"{side}_ids"]))
        if b - a:
            out.append(f"{team} in: " + ", ".join(nm.get(x, str(x)) for x in sorted(b - a)))
        if a - b:
            out.append(f"{team} out: " + ", ".join(nm.get(x, str(x)) for x in sorted(a - b)))
        if prev[f"{side}_goalie"] != cur[f"{side}_goalie"]:
            out.append(f"{team} goalie: {prev[f'{side}_goalie_name']} → {cur[f'{side}_goalie_name']}")
    if prev.overrides != cur.overrides:
        po, co = json.loads(prev.overrides), json.loads(cur.overrides)
        keys = sorted(set(po) | set(co))
        ch = [k for k in keys if po.get(k) != co.get(k)]
        out.append("Overrides changed: " + ", ".join({"players": "player ratings", "goalie_sv": "goalie save %"}.get(k, k)
                                                      for k in ch))
    dm = cur.p_home - prev.p_home
    if abs(dm) >= 0.01:
        out.append(f"{home} win {prev.p_home:.0%} → {cur.p_home:.0%}")
    if abs(cur.exp_total - prev.exp_total) >= 0.2:
        out.append(f"Projected total {prev.exp_total:.1f} → {cur.exp_total:.1f}")
    a, b = json.loads(prev.top), json.loads(cur.top)
    mv = sorted(((k, b[k][0] - a[k][0]) for k in set(a) & set(b)), key=lambda x: -abs(x[1]))
    mv = [(k, d) for k, d in mv if abs(d) >= 0.15][:4]
    if mv:
        out.append("Biggest player moves: " + ", ".join(f"{nm.get(int(k), k)} {d:+.2f} pts" for k, d in mv))
    return out or ["No change"]


def history_tab(row, pr: dict):
    if row is None:
        st.info("Line history is kept for scheduled games.")
        return
    h = GR.load_history(int(row.nll_id))
    if h.empty:
        st.info("No saves yet. The refresh job saves each game's projection about 30 hours before it starts and every "
                "30 minutes on game day; every save appears here.", icon=":material/hourglass_empty:")
        return
    home, away = pr["home"], pr["away"]
    t = pd.DataFrame({
        "Saved": [ui.et(x, "%a %b %d · %I:%M %p ET") for x in h.taken_at],
        "Before start": [f"{int(m) // 60}h {int(m) % 60:02d}m" if pd.notna(m) and m >= 0 else "—" for m in h.minutes_before],
        "Proj": [f"{a:.1f} – {b:.1f}" for a, b in zip(h.xg_away, h.xg_home)],
        f"{home} win": h.p_home, "Moneyline": [f"{away} {american(1 - p)} / {home} {american(p)}" for p in h.p_home],
        "Spread": [f"{home if f else away} -{s:g} {american(c)}" for f, s, c in zip(h.fav_home, h.spread, h.p_fav_cover)],
        "Total": [f"o{t:g} {american(p)}" for t, p in zip(h.total, h.p_over)],
        "Goalies": [f"{a} / {b}" for a, b in zip(h.away_goalie_name, h.home_goalie_name)]})
    t, cfg = pct_cols(t, [f"{home} win"])
    st.dataframe(t.iloc[::-1], hide_index=True, width="stretch", column_config=cfg)
    if len(h) >= 2:
        import altair as alt
        d = pd.DataFrame({"t": pd.to_datetime(h.taken_at), "Home win": h.p_home, "Total": h.exp_total})
        st.altair_chart(alt.Chart(d).mark_line(point=True, color=C.PROJ).encode(
            x=alt.X("t:T", title=None), y=alt.Y("Home win:Q", title=f"{home} win", axis=alt.Axis(format="%"),
                                                 scale=alt.Scale(zero=False))).properties(height=200), width="stretch")
    st.markdown("##### What changed between saves")
    for i in range(len(h) - 1, 0, -1):
        cur, prev = h.iloc[i], h.iloc[i - 1]
        st.markdown(f"**{ui.et(cur.taken_at, '%a %I:%M %p ET')}** vs {ui.et(prev.taken_at, '%a %I:%M %p ET')}")
        st.markdown("\n".join(f"- {esc(x)}" for x in _diff(prev, cur, home, away)))
    st.caption(f"First save {ui.et(h.taken_at.iloc[0])}. Lines are the balanced half-point lines at each save, true "
               "odds (no margin).")


# ---------------------------------------------------------------- BOSS
def boss_tab(D: dict, pr: dict, day: str, gid):
    from nll import boss
    st.markdown("One JSON per game for the BOSS Tool (same format as the PLL export): every player prop with its "
                "balanced line, ladder and `ge_probs` (true probabilities), plus moneyline, spread and total, priced "
                "off this simulation with a 4.5% hold on the quoted odds. Uses the saved lineups and overrides.")
    js = boss.to_json(D, pr["players"], pr["home"], pr["away"], str(day)[:10],
                      game_meta={"game_id": gid, "playoff": False})
    st.download_button("Download BOSS file", js, boss.filename(pr["home"], pr["away"], str(day)[:10]),
                       "application/json", type="primary", icon=":material/download:")
    with st.expander("Preview"):
        d = json.loads(js)
        st.json({"meta": d["meta"], "game": d["game"], "players": f"{len(d['players'])} players"}, expanded=False)
