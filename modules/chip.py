# modules/chip.py
# Our logo and the glowing AI chip (drawn by assets/chip.js).

import base64
from pathlib import Path

import streamlit as st

_logo_code = base64.b64encode(Path("assets/logo.svg").read_bytes()).decode()
LOGO = f'<img class="kf-logo" alt="" src="data:image/svg+xml;base64,{_logo_code}">'


def show_chip(full_screen=False):
    """Draw the chip: small by default, or behind the whole page."""
    full = ' data-full="1"' if full_screen else ""
    script = Path("assets/chip.js").read_text()
    st.html(f'<div class="kf-chip" aria-hidden="true"{full}></div>'
            f'<script>{script}</script>', unsafe_allow_javascript=True)
