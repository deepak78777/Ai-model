import streamlit as st

from clipgenius.ui import render_sidebar, render_transcription_studio

st.set_page_config(page_title="Transcription Studio · ClipGenius", page_icon="🎙️", layout="wide")
render_sidebar()
render_transcription_studio()
