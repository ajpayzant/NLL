"""Raw data sources (all open, no login).

1. nllstats.com JSON dump  - history: per-player game lines, goals, penalties, players (2005+; we use 2006+)
2. aordev schedule feed    - official schedule, scores, status, playoff rounds (season_id 226 = 2026-27)
3. nll.com game pages      - official box scores (2022-23+), used for the live season + cross-checks
4. nll.com /players/       - current rosters with positions
5. nll.com weekly Injury Report posts (WordPress API) - Out / Doubtful / Questionable by team
"""
from __future__ import annotations

import html as H
import io
import json
import re
import zipfile

import pandas as pd

from .http import get
from .paths import CACHE, NLLCOM

NLLSTATS_ZIP = "https://nllstats.com/json/jsonfiles.zip"
SCHED = "https://nllstatsapp.aordev.com/"
NLLCOM_GAME = "https://www.nll.com/game/{}/"
WP_POSTS = "https://www.nll.com/wp-json/wp/v2/posts"


# ---------------------------------------------------------------- 1. nllstats dump
def nllstats_dump(refresh: bool = True) -> dict[str, pd.DataFrame]:
    """History dump. nllstats.com is a small site and sometimes fails a download; the last good
    zip (kept between Action runs by actions/cache) is used then, since it only changes weekly."""
    p = CACHE / "nllstats_jsonfiles.zip"
    if refresh or not p.exists():
        try:
            body = get(NLLSTATS_ZIP, timeout=300, tries=5).content
            zipfile.ZipFile(io.BytesIO(body)).testzip()      # reject a truncated / HTML error body
            p.write_bytes(body)
        except (RuntimeError, zipfile.BadZipFile) as e:
            if not p.exists():
                raise
            print(f"nllstats dump download failed, using the cached copy: {e}", flush=True)
    z = zipfile.ZipFile(io.BytesIO(p.read_bytes()))
    out = {}
    for f in ["games", "game_scoring", "goals", "penalties", "players", "teams"]:
        d = json.loads(z.read(f + ".json"))
        out[f] = pd.DataFrame(d[f])
        if f == "games":
            out["_stamp"] = d.get("now")
    return out


# ---------------------------------------------------------------- 2. schedule feed
def schedule(season_id: int, phase: str = "REG") -> pd.DataFrame:
    d = get(SCHED, params=dict(data_type="schedule", mode="full", phase=phase, season_id=season_id)).json()
    rows = []
    for w in d or []:
        for m in w.get("matches") or []:
            a, h = m["squads"]["away"], m["squads"]["home"]
            st = m.get("status") or {}
            rows.append(dict(
                nll_id=int(m["id"]), season_id=season_id, phase=phase, week=w.get("code"),
                round=(m.get("type") or {}).get("code"),
                date=(m.get("date") or {}).get("startDate") or (m.get("date") or {}).get("utcMatchStart", "")[:10],
                start_utc=(m.get("date") or {}).get("utcMatchStart"),
                away=a.get("code"), home=h.get("code"), away_name=a.get("displayName"), home_name=h.get("displayName"),
                ag=(a.get("score") or {}).get("goals"), hg=(h.get("score") or {}).get("goals"),
                status=st.get("code"), period=st.get("period"), venue=(m.get("venue") or {}).get("name"),
                winner_squad=m.get("winningSquadId"), away_squad=a.get("id"), home_squad=h.get("id")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. nll.com box scores
def _clean(s: str) -> str:
    return H.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def _pid(s: str):
    m = re.search(r"/players/(\d+)/", s)
    return int(m.group(1)) if m else None


def parse_game_page(t: str, nll_id: int) -> dict | None:
    """Parse an nll.com game page. Returns None when the page has no box score (pre-2022-23 shells, future games)."""
    if "player_stats_table" not in t or "/players/" not in t[t.find("PLAYER STATS"):]:
        return None
    out = dict(nll_id=nll_id, players=[], goalies=[], team=[], quarters=[], goals=[], pens=[])
    for side in ["away", "home"]:
        m = re.search(rf"id='{side}_team'.*?(?=id='home_team'|Newsletter signup|<footer)", t, flags=re.S)
        for tb in re.findall(r"<table.*?</table>", m.group(0) if m else "", flags=re.S):
            heads = [_clean(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", tb, flags=re.S)]
            goalie = "SAVES" in heads
            for tr in re.findall(r"<tr>(.*?)</tr>", tb, flags=re.S):
                tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
                if not tds or "/players/" not in tds[0]:
                    continue
                num = re.search(r"class='number'>([^<]*)<", tds[0])
                nm = re.search(r"player_name'>(.*?)</span>", tds[0], flags=re.S)
                rec = dict(side=side, pid=_pid(tds[0]), name=_clean(nm.group(1)) if nm else "",
                           num=(num.group(1).strip() if num else None))
                for h, v in zip(heads[1:], [_clean(x) for x in tds[1:]]):
                    rec[h] = v
                out["goalies" if goalie else "players"].append(rec)
    ts = re.search(r"TEAM STATS.*?</table>", t, flags=re.S)
    if ts:
        heads = [_clean(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", ts.group(0), flags=re.S)]
        rows = [[_clean(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S)]
                for r in re.findall(r"<tr>(.*?)</tr>", ts.group(0), flags=re.S)]
        rows = [r for r in rows if len(r) == len(heads)]
        for side, r in zip(["away", "home"], rows):
            out["team"].append(dict(side=side, **{h: v for h, v in zip(heads[1:], r[1:])}))
    bq = re.search(r"BOX SCORE.*?</table>", t, flags=re.S)
    if bq:
        out["quarters"] = [[_clean(x) for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, flags=re.S)]
                           for r in re.findall(r"<tr>(.*?)</tr>", bq.group(0), flags=re.S)]
    ss = t[t.find("SCORING SUMMARY"):t.find("PENALTY SUMMARY")]
    for q, body in re.findall(r"class='quarter'>([^<]+)</span>(.*?)(?=class='quarter'>|$)", ss, flags=re.S):
        for it in re.findall(r"<div class='summary_item'>(.*?)</div>", body, flags=re.S):
            tm = re.search(r"class='time'>([^<]*)<", it)
            tags = [x.upper() for x in re.findall(r"<span class='(pp|sh|en|ps)'>", it)]
            pl = re.search(r"class='player'>(.*?)</span><span class='away_score", it, flags=re.S)
            links = re.findall(r"href='(/players/\d+/[^']*)'", pl.group(1)) if pl else []
            sc = re.findall(r"class='(away|home)_score( scored)?\s*'>(\d+)<", it)
            out["goals"].append(dict(
                q=q, time=tm.group(1).strip() if tm else None, tags=",".join(tags),
                scorer=_pid(links[0]) if links else None, a1=_pid(links[1]) if len(links) > 1 else None,
                a2=_pid(links[2]) if len(links) > 2 else None,
                team=next((s for s, f, _ in sc if f), None),
                away_score=int(sc[0][2]) if sc else None, home_score=int(sc[1][2]) if len(sc) > 1 else None))
    ps = t[t.find("PENALTY SUMMARY"):t.find("PLAYER STATS")]
    for q, body in re.findall(r"class='quarter'>([^<]+)</span>(.*?)(?=class='quarter'>|$)", ps, flags=re.S):
        for it in re.findall(r"<div class='summary_item'>(.*?)</div>", body, flags=re.S):
            out["pens"].append(dict(q=q, pid=_pid(it), text=re.sub(r"\s+", " ", _clean(re.sub(r"<span", " <span", it)))))
    return out


def game_box(nll_id: int, refresh: bool = False) -> dict | None:
    """Parsed box score for one game, cached as data/nllcom/<id>.json (committed)."""
    p = NLLCOM / f"{nll_id}.json"
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf8"))
    t = get(NLLCOM_GAME.format(nll_id), timeout=120, delay=1.0).text
    box = parse_game_page(t, nll_id)
    if box:
        p.write_text(json.dumps(box), encoding="utf8")
    return box


# ---------------------------------------------------------------- 4. rosters
def rosters() -> pd.DataFrame:
    t = get("https://www.nll.com/players/", timeout=120).text
    rows = []
    for tr in re.findall(r"<tr><td class=' name'.*?</tr>", t, flags=re.S):
        pid = _pid(tr)
        name = _clean(re.search(r"class='image_hold'>.*?</div>(.*?)</a>", tr, flags=re.S).group(1))
        team = re.search(r"class='location'>([^<]*)</span><span class='name'>([^<]*)<", tr)
        cell = lambda c: (re.search(rf"class='data {c}'[^>]*>([^<]*)<", tr) or [None, ""])[1].strip()
        img = re.search(r"background-image:url\(([^)]+)\)", tr)
        logo = re.search(r"<img src='([^']+_Icon_RGB\.svg)'", tr)
        rows.append(dict(pid=pid, name=name, team_name=f"{team.group(1)} {team.group(2)}" if team else None,
                         num=cell("jersey"), height=cell("height"), weight=cell("weight"), pos=cell("position") or None,
                         photo=img.group(1).replace("-80x120", "") if img else None, logo=logo.group(1) if logo else None))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. injury reports
def injury_reports(n: int = 20) -> pd.DataFrame:
    posts = get(WP_POSTS, params={"search": "Injury Report", "per_page": n,
                                  "_fields": "id,date,title,content"}).json()
    rows = []
    for p in posts:
        title = H.unescape(p["title"]["rendered"])
        if "injury report" not in title.lower():
            continue
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", p["content"]["rendered"], flags=re.S):
            c = [_clean(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
            if len(c) >= 3 and c[0].upper() != "TEAM":
                rows.append(dict(post_id=p["id"], posted=p["date"], title=title, team_city=c[0].upper(),
                                 player=c[1], status=c[2]))
    return pd.DataFrame(rows)
