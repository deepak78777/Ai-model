import streamlit as st

from clipgenius.ui import render_sidebar, render_video_explorer

st.set_page_config(page_title="Video Explorer · ClipGenius", page_icon="🔎", layout="wide")
render_sidebar()
render_video_explorer()
