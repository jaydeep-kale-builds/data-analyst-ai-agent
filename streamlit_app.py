import streamlit as st
from app.ui.home import render_home

st.set_page_config(page_title="Analytixora - Data Analyst AI Agent", layout="wide")
render_home()
