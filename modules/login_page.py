# modules/login_page.py
# The sign-in page. Its colours are in assets/login.css.
 
from pathlib import Path
 
import streamlit as st
 
from modules.chip import LOGO, show_chip
 
 
def show_login_page():
    """Shown to anyone who is not signed in yet."""
    st.html(f"<style>{Path('assets/login.css').read_text()}</style>")
    show_chip(full_screen=True)
    with st.container(key="login"):
        st.html(f'<div class="lg-brand">{LOGO}<span>KnowFlow AI</span></div>'
                '<h1 class="lg-title">RAG-Powered<br>Document<br>Intelligence</h1>'
                '<p class="lg-text">Upload your documents, type a question, and get '
                'the answer with its page number.</p>')
        if "is_logged_in" not in st.user:  # no [auth] section in the secrets yet
            st.warning("Login is not set up yet. Add the [auth] settings to the app's secrets.")
        else:
            st.button("Sign in with Google", type="primary", on_click=st.login)
 