"""Shared Streamlit presentation helpers."""

from __future__ import annotations

import textwrap as _tw

import streamlit as st


def render_card(
    title: str,
    content_html: str,
    gradient: str = "linear-gradient(135deg,#00D2FF 0%,#7B2FFF 55%,#FF0080 100%)",
    icon: str = "",
) -> None:
    # Strip leading indentation + surrounding whitespace so Streamlit's markdown
    # parser never sees 4-space-indented lines and misinterprets them as code blocks.
    content_html = _tw.dedent(content_html).strip()
    title_block = (
        f'<div class="card-title">{icon + " " if icon else ""}{title}</div>'
        if title
        else ""
    )
    html = (
        f'<div class="gc-wrapper" style="background:{gradient};">'
        f'<div class="gc-inner">{title_block}{content_html}</div>'
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)
