from html import escape
from pathlib import Path

import streamlit as st


STYLESHEET = Path(__file__).resolve().parents[1] / "assets" / "finrag.css"


def apply_style() -> None:
    st.html(f"<style>{STYLESHEET.read_text(encoding='utf-8')}</style>")
    with st.sidebar:
        st.html(
            '<div class="finrag-brand"><span class="finrag-mark" aria-hidden="true">F</span>'
            '<div><div class="finrag-brand-name">FinRAG</div>'
            '<div class="finrag-brand-subtitle">Recherche financière</div></div></div>'
        )


def banner(title: str, description: str) -> None:
    st.html(f'<div class="finrag-banner"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')
