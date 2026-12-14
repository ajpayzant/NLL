"""Team identity shared by the Projections and Analytics apps: names, colours, logos.

Current teams: the official marks nll.com itself serves (its schedule / standings pages), loaded by the visitor's
browser straight from nll.com. Folded franchises and teams nll.com no longer shows (Ottawa, Philadelphia, Oshawa's own
mark, ...) come from assets/logos/ (nll.com's legacy team gifs and the teams' Wikipedia logos, backgrounds made
transparent) and are embedded as data URIs, so they work in img tags, table image columns and charts alike, with no
outside request. Any team still without a logo gets a coloured initials badge, so every spot renders.
"""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

_U = "https://www.nll.com/wp-content/uploads/"
LEAGUE_LOGO = _U + "2023/10/40NLL_Primary-Logo_RGB_onWHT.svg"

TEAM_NAME = {"BUF": "Buffalo Bandits", "CGY": "Calgary Roughnecks", "COL": "Colorado Mammoth", "GA": "Georgia Swarm",
             "HFX": "Halifax Thunderbirds", "LV": "Las Vegas Desert Dogs", "OSH": "Oshawa FireWolves",
             "ROC": "Rochester Knighthawks", "SD": "San Diego Seals", "SSK": "Saskatchewan Rush", "TOR": "Toronto Rock",
             "VAN": "Vancouver Warriors", "PHI": "Philadelphia Wings", "OTT": "Ottawa Black Bears", "ALB": "Albany FireWolves",
             "PCL": "Panther City", "NY": "New York Riptide", "NE": "New England Black Wolves",
             "ARI": "Arizona Sting", "BOS": "Boston Blazers", "CHI": "Chicago Shamrox", "EDM": "Edmonton Rush",
             "MIN": "Minnesota Swarm", "NYT": "New York Titans", "ORL": "Orlando Titans", "POR": "Portland LumberJax",
             "SJ": "San Jose Stealth", "WAS": "Washington Stealth"}

COLOR = {"BUF": "#F26522", "CGY": "#C8102E", "COL": "#7B2D3B", "GA": "#B3995D", "HFX": "#0A2240", "LV": "#8E7740",
         "OSH": "#D1202F", "ROC": "#5B2C83", "SD": "#00A6A6", "SSK": "#00843D", "TOR": "#00205B", "VAN": "#1B365D",
         "ALB": "#D1202F", "PHI": "#E31837", "OTT": "#000000", "PCL": "#5C2D91", "NY": "#00A3E0", "NE": "#231F20",
         "ARI": "#8C1D18", "BOS": "#C8102E", "CHI": "#00843D", "EDM": "#5B6770", "MIN": "#F2A900", "NYT": "#F47B20",
         "ORL": "#F47B20", "POR": "#B8860B", "SJ": "#C8102E", "WAS": "#6E7378"}

LOGO = {
    "BUF": _U + "2023/10/Buffalo-Bandits_Icon_RGB.svg",
    "CGY": _U + "2023/10/Calgary-Roughnecks_Icon_RGB__onBLK.svg",
    "COL": _U + "2023/10/Colorado-Mammoth_Icon_RGB.svg",
    "GA": _U + "2024/09/Georgia-Swarm_Primary_RGB_4C.png",
    "HFX": _U + "2023/10/Halifax-Thunderbirds_Icon_RGB.svg",
    "LV": _U + "2023/10/Las-Vegas-Desert-Dogs_Icon_RGB.svg",
    "OSH": _U + "2023/10/Albany-FireWolves_Icon_RGB.svg",      # nll.com still uses the FireWolves icon after the move
    "ALB": _U + "2023/10/Albany-FireWolves_Icon_RGB.svg",
    "ROC": _U + "2026/07/ROC_Primary_onWHT.svg",
    "SD": _U + "2023/10/San-Diego-Seals_Icon_RGB.svg",
    "SSK": _U + "2023/10/Saskatchewan-Rush_Icon_RGB.svg",
    "TOR": _U + "2023/10/Toronto-Rock_Logo_RGB_onBLK.svg",
    "VAN": _U + "2024/09/Vancouver-Warriors__Primary_RGB_4C-1.png",
}

_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "logos"
_MIME = {".png": "image/png", ".svg": "image/svg+xml"}


def _local_logos() -> dict[str, str]:
    out = {}
    for f in sorted(_ASSETS.glob("*.*")) if _ASSETS.exists() else []:
        if f.suffix.lower() in _MIME:
            out[f.stem.upper()] = f"data:{_MIME[f.suffix.lower()]};base64,{base64.b64encode(f.read_bytes()).decode()}"
    return out


# local files fill the gaps, and override nll.com where a team's own mark is better (Oshawa's own, not Albany's)
LOGO.update(_local_logos())


def team_name(t: str) -> str:
    return TEAM_NAME.get(t, t)


def logo_url(t: str) -> str | None:
    return LOGO.get(t)


def logo(t: str, size: int = 20, title: bool = True) -> str:
    """Inline HTML: the team's logo, or a coloured initials badge when there isn't one."""
    tip = f' title="{escape(team_name(t))}"' if title else ""
    u = LOGO.get(t)
    if u:
        return (f'<img src="{u}" alt="{escape(t)}"{tip} style="width:{size}px;height:{size}px;object-fit:contain;'
                f'vertical-align:middle;flex:0 0 {size}px">')
    return (f'<span{tip} style="display:inline-flex;align-items:center;justify-content:center;width:{size}px;'
            f'height:{size}px;border-radius:50%;background:{COLOR.get(t, "#888")};color:#fff;font-size:{max(size // 2.6, 7):.0f}px;'
            f'font-weight:700;vertical-align:middle;flex:0 0 {size}px">{escape(t[:3])}</span>')


def team_chip(t: str, size: int = 20, long: bool = True) -> str:
    """Logo + team name on one line."""
    return (f'<span style="display:inline-flex;align-items:center;gap:6px">{logo(t, size, title=False)}'
            f'<span>{escape(team_name(t) if long else t)}</span></span>')


def image_column(df, team_col: str, col: str = " "):
    """Add a logo URL column for st.column_config.ImageColumn (teams without a logo get None)."""
    df.insert(0, col, df[team_col].map(LOGO))
    return df
