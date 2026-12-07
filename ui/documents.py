import streamlit as st

from ui.metrics import PROCESSED, read_json
from ui.style import banner


def render() -> None:
    banner("Documents du corpus", "Consultez les sources officielles et les caractéristiques de l’index utilisé par FinRAG.")
    try:
        corpus = read_json(PROCESSED / "ingestion_stats.json")
    except (OSError, ValueError):
        st.error("Statistiques du corpus indisponibles. Restaurez le fichier ingestion_stats.json.")
        return

    columns = st.columns(4)
    for column, label, key in zip(columns, ("Rapports", "Pages PDF", "Pages exploitables", "Passages indexés"),
                                  ("document_count", "page_count", "usable_page_count", "chunk_count"), strict=True):
        column.metric(label, corpus[key], border=True)

    st.subheader("Rapports financiers")
    for report in sorted(corpus["documents"], key=lambda item: item["company"]):
        with st.container(border=True):
            info, action = st.columns([3, 1], vertical_alignment="center")
            with info:
                st.markdown(f"**{report['company']}** · {report['year']}")
                st.caption(f"{report['document']} · {report['pages']} pages PDF · {report['chunks']} passages")
            with action:
                st.link_button("PDF officiel", report["source_url"], icon=":material/open_in_new:", width="stretch")

    st.subheader("Indexation")
    st.write("PyMuPDF extrait le texte page par page. Le découpage conserve le numéro de page PDF pour les citations. "
             f"E5 encode les passages en vecteurs de {corpus['embedding_dimension']} dimensions, stockés dans Qdrant. "
             "BM25 indexe les mêmes passages pour la recherche par mots-clés.")
    st.caption("La page 91 du rapport Amazon a été écartée faute de texte exploitable.")


if __name__ == "__main__":
    render()
