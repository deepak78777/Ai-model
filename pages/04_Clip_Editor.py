import streamlit as st

from clipgenius.ui import render_sidebar, render_clip_editor

st.set_page_config(page_title="Clip Editor · ClipGenius", page_icon="✂️", layout="wide")
render_sidebar()
render_clip_editor()
