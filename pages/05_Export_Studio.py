import streamlit as st

from clipgenius.ui import render_sidebar, render_export_studio

st.set_page_config(page_title="Export Studio · ClipGenius", page_icon="📦", layout="wide")
render_sidebar()
render_export_studio()
