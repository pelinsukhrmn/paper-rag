"""Web interface. Run: streamlit run app.py"""

import streamlit as st

from paper_rag.config import PAPERS
from paper_rag.generate import answer
from paper_rag.retrieve import MODES, Retriever

st.set_page_config(page_title="paper-rag", layout="centered")
st.title("paper-rag")
st.caption("Ask about seven computer vision papers, in English or Turkish.")


@st.cache_resource
def get_retriever() -> Retriever:
    return Retriever()


with st.sidebar:
    paper = st.selectbox("Paper", ["All", *PAPERS])
    mode = st.selectbox("Retrieval", MODES, index=MODES.index("rerank"))
    k = st.slider("Passages", 1, 10, 5)
    backend = st.selectbox("Answer with", ["ollama", "hf", "passages only"])

question = st.text_input("Question", placeholder="How is SAM's image encoder pre-trained?")
if question:
    source = None if paper == "All" else paper
    hits = get_retriever().search(question, k, mode, source)
    supporting = None
    if backend != "passages only":
        try:
            with st.spinner("Writing the answer..."):
                result = answer(question, hits, backend)
        except Exception as error:  # e.g. Ollama is not running
            st.error(f"The {backend} backend failed: {error}")
        else:
            supporting = result.source
            st.markdown(result.text)
            if supporting:
                chunk = hits[supporting - 1].chunk
                st.success(f"Source: {chunk.source}, p. {chunk.page}")
    st.subheader("Passages")
    for i, h in enumerate(hits, start=1):
        label = f"[{i}] {h.chunk.source}, p. {h.chunk.page}"
        with st.expander(label, expanded=i == supporting):
            st.write(h.chunk.text)
            st.link_button("Open on arXiv", f"https://arxiv.org/abs/{PAPERS[h.chunk.source]}")
