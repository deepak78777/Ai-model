from __future__ import annotations

import logging

import streamlit as st

from clipgenius.ui import render_dashboard, render_sidebar

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(
    page_title="ClipGenius AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
render_dashboard()
