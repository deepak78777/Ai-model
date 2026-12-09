import streamlit as st

from clipgenius.ui import render_sidebar, render_topic_generator

st.set_page_config(page_title="Topic Generator · ClipGenius", page_icon="💡", layout="wide")
render_sidebar()
render_topic_generator()
