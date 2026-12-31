"""Small Streamlit UI. Rendered values are text, not raw HTML."""

from __future__ import annotations

import logging

import streamlit as st

from rag_assistant.config import get_settings
from rag_assistant.generate import answer
from rag_assistant.observability import configure, start_span
from rag_assistant.query import QueryError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="Local RAG (fictif)", layout="centered")

st.title("Assistant RAG local")
st.warning(
    "Les documents indexés sont **entièrement fictifs** (contrats et fiches de paie de démonstration). "
    "Aucune donnée réelle, aucun secret d'entreprise."
)

settings = get_settings()
configure(settings)
st.caption(
    f"Modèle : `{settings.ollama_model}` · embeddings : "
    f"{'déterministes (tests)' if settings.use_fake_embeddings else settings.ollama_embed_model} · "
    f"collection : `{settings.collection_name}`"
)

with st.form("ask"):
    question = st.text_area(
        "Question",
        max_chars=settings.max_query_chars,
        placeholder="Ex. Quel est le salaire net de Camille Dupont en janvier 2026 ?",
        height=100,
    )
    submitted = st.form_submit_button("Interroger")

if submitted:
    try:
        with start_span("rag.ui.ask", {"rag.operation": "ui_ask"}):
            result = answer(question, settings)
    except QueryError as exc:
        st.error(str(exc))
    except Exception:
        logging.exception("rag_query_failed")
        st.error("La requête a échoué. Vérifiez qu'Ollama tourne et que l'ingestion a été lancée.")
    else:
        st.subheader("Réponse")
        st.write(result.text)
        st.subheader("Sources")
        if not result.sources:
            st.info("Aucune source.")
        for chunk in result.sources:
            label = chunk.source
            if chunk.score is not None:
                label = f"{label} · score {chunk.score:.3f}"
            with st.expander(label):
                st.text(chunk.content[:1500])
