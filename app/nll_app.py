"""NLL Projections - entry point.

    python -m streamlit run app/nll_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="NLL Projections", layout="wide", page_icon="🥍")
pages = [
    st.Page("views/game_center.py", title="Game Center", icon="🎯", default=True),
    st.Page("views/props.py", title="Player Props", icon="👤"),
    st.Page("views/lineups.py", title="Lineups & Overrides", icon="🎛️"),
    st.Page("views/season.py", title="Season & Standings", icon="🏆"),
    st.Page("views/player_season.py", title="Player Season", icon="📈"),
    st.Page("views/ratings.py", title="Player Ratings", icon="📊"),
    st.Page("views/results.py", title="Results & Grading", icon="📋"),
    st.Page("views/method.py", title="Model & Data", icon="📚"),
]
st.navigation(pages).run()
