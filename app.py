import streamlit as st

from ui.style import apply_style


st.set_page_config(page_title="FinRAG", page_icon=":material/query_stats:", layout="wide")
apply_style()

pages = [
    st.Page("ui/assistant.py", title="Assistant", icon=":material/forum:", default=True),
    st.Page("ui/evaluation.py", title="Évaluation", icon=":material/bar_chart:"),
    st.Page("ui/documents.py", title="Documents", icon=":material/description:"),
]
page = st.navigation(pages, position="hidden")
with st.sidebar:
    for destination in pages:
        st.page_link(destination, label=destination.title, icon=destination.icon)
page.run()
