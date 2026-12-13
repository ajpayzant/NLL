"""Roster list status from the official NLL transactions log (nll.com/news/transactions, via the WordPress API).

nll.com's /players/ page only lists players on active rosters. Teams also hold the rights to players on the
Hold Out, Injured Reserve, Physically Unable to Perform, Protected, Suspended, Practice Player, Retired and
Draft lists. Walking every move in date order gives each player's latest team and list.

    python -m nll.transactions        # print current non-active lists by team
"""
from __future__ import annotations

import html as H
import re

import pandas as pd

from .http import get

WP = "https://www.nll.com/wp-json/wp/v2/posts"
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"

# list names as written in the log -> canonical
LISTS = {
    "active roster": "Active",
    "hold out list": "Hold Out", "holdout list": "Hold Out",
    "short term hold out list": "Short Term Hold Out", "short term holdout list": "Short Term Hold Out",
    "short term hold list": "Short Term Hold Out",
    "injured reserve list": "Injured Reserve", "injured reserve-season ending list": "IR (season)",
    "physically unable to perform list": "PUP",
    "practice player list": "Practice", "practice list": "Practice",
    "protected player list": "Protected", "suspended list": "Suspended", "retired list": "Retired",
    "draft list": "Draft List", "evaluation list": "Evaluation", "covid protocol list": "Covid Protocol",
    "restricted free agent list": "RFA", "unrestricted free agent list": "UFA",
}
# lists whose players a team still owns but who are NOT dressing now
RIGHTS_HELD = {"Hold Out", "Short Term Hold Out", "Injured Reserve", "IR (season)", "PUP", "Protected", "Suspended",
               "Practice", "Retired", "Draft List", "Evaluation", "Covid Protocol", "RFA"}


# rights held, not dressing, could return this season (shown on Teams, activatable by override)
RESERVE = {"Hold Out", "Short Term Hold Out", "Injured Reserve", "IR (season)", "PUP", "Protected", "Suspended"}


def _list(name: str) -> str | None:
    return LISTS.get(re.sub(r"\s+", " ", name.strip().lower()))


def _names(blob: str) -> list[str]:
    """'Practice Player's Axel Sanderson and Jake Darlison' -> ['Axel Sanderson', 'Jake Darlison']."""
    blob = re.sub(r"(?i)\b(protected\s+)?practice\s+player\W{0,2}s?\b", "", blob)
    blob = re.sub(r"(?i)\b(goaltender|goalie|forward|defenseman|defender|transition|rookie)\b", "", blob)
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", blob)
    return [re.sub(r"\s+", " ", p).strip(" .") for p in parts if len(p.strip()) > 2]


def raw() -> list[tuple[str, str]]:
    """[(date, sentence)] newest first, straight from the post."""
    j = get(WP, params={"slug": "transactions", "_fields": "content"}, timeout=120).json()
    c = j[0]["content"]["rendered"]
    out, day = [], None
    for _, x in re.findall(r"<(p|h\d|li)[^>]*>(.*?)</\1>", c, flags=re.S):
        s = H.unescape(re.sub(r"<[^>]+>", "", x)).replace("\xa0", " ").replace("�", "'").strip()
        if not s:
            continue
        m = re.fullmatch(rf"({MONTHS})\s+\d{{1,2}},\s*\d{{4}}", s)
        if m:
            day = str(pd.Timestamp(s).date())
            continue
        if day:
            out.extend((day, t.strip()) for t in re.split(r"(?<=\.)\s+(?=The )", s) if t.strip())
    return out


PLACED = re.compile(r"^The (?P<team>.+?) have placed (?P<who>.+?) on the (?P<to>[A-Za-z\- ]+?(?:List|Roster))"
                    r"(?: from the (?P<frm>[A-Za-z\- ]+?(?:List|Roster)))?\b", re.I)
SIGNED = re.compile(r"^The (?P<team>.+?) have (?:signed|re-signed|sighed) (?P<who>.+?)(?: to (?:a|an) .*?agreement)?"
                    r"(?:\s*(?:and have placed (?:him|them) on| to) the (?P<to>[A-Za-z\- ]+?(?:List|Roster)))?"
                    r"(?: from the [A-Za-z\- ]+?(?:List|Roster))?\s*\.?$", re.I)
RELEASED = re.compile(r"^The (?P<team>.+?) have released (?P<who>.+?)(?: from the (?P<frm>[A-Za-z\- ]+?(?:List|Roster)))?\b", re.I)
TRADED = re.compile(r"^The (?P<team>.+?) have traded (?P<who>.+?) to the (?P<to>.+?)(?: in exchange| for |\.|$)", re.I)


def moves() -> pd.DataFrame:
    """One row per (date, team, player, action, list) parsed from the log, oldest first."""
    rows = []
    for day, s in raw():
        for rx, act in ((PLACED, "placed"), (TRADED, "traded"), (RELEASED, "released"), (SIGNED, "signed")):
            m = rx.match(s)
            if not m:
                continue
            d = m.groupdict()
            if act == "traded":
                who = re.split(r"(?i),? (?:and )?(?:the |a |their |its |\d)", d["who"])[0]
                for n in _names(who):
                    rows.append(dict(date=day, team=d["team"], player=n, action="traded", to_list="Active",
                                     to_team=d["to"].strip(), text=s))
                break
            to = _list(d.get("to") or "") if d.get("to") else ("Active" if act == "signed" else None)
            if act == "signed" and d.get("to") is None and "draft list" in s.lower():
                to = "Draft List"
            for n in _names(d["who"]):
                rows.append(dict(date=day, team=d["team"], player=n, action=act, to_list=to, to_team=None, text=s))
            break
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    m["seq"] = range(len(m))[::-1]            # the log is newest first; keep order within a day
    return m.sort_values(["date", "seq"]).reset_index(drop=True)


def status(team_names: dict[str, str]) -> pd.DataFrame:
    """Latest team + list per player. team_names: {'San Diego Seals': 'SD', ...} (full names as in the log)."""
    m = moves()
    if m.empty:
        return m
    norm = {k.lower(): v for k, v in team_names.items()}
    code = lambda t: norm.get(str(t).lower().replace("the ", "").strip())
    cur: dict[str, dict] = {}
    for r in m.itertuples():
        key = r.player.lower()
        if r.action == "released":
            if key in cur and cur[key]["team"] == code(r.team):
                cur[key] = dict(player=r.player, team=None, list="Released", date=r.date, text=r.text)
            continue
        if r.action == "traded":
            cur[key] = dict(player=r.player, team=code(r.to_team), list=cur.get(key, {}).get("list") or "Active",
                            date=r.date, text=r.text)
            continue
        if r.to_list:
            cur[key] = dict(player=r.player, team=code(r.team), list=r.to_list, date=r.date, text=r.text)
    out = pd.DataFrame(cur.values())
    return out[out.team.notna()].reset_index(drop=True)


if __name__ == "__main__":
    from .brand import TEAM_NAME
    st = status({v: k for k, v in TEAM_NAME.items()})
    cur = st[st.date >= "2026-07-01"]
    print(cur[cur.list != "Active"].sort_values(["team", "list"])[["team", "list", "player", "date"]].to_string())
