''' A. Marsili 13/10/26
streamlit app to talk to my PhD
using retrieval.py and generation.py'''

import streamlit as st
from src.retrieval import Retriever
from src.generation import generate_answer
from pathlib import Path
import os
import pymupdf
# import streamlit.components.v1 as components #deprecated, use st.iframe instead

PDF_DIR = Path("static") # so the file can be served by streamlit cloud
PDF_FILE = PDF_DIR / "VD2_MARSILI_AURELIEN_21112012.pdf"
# bridge for secrets on streamlit cloud
# if "MISTRAL_API_KEY" in st.secrets:
#     os.environ["MISTRAL_API_KEY"] = st.secrets["MISTRAL_API_KEY"]


st.set_page_config(page_title="Talk to My PhD", page_icon="🎓",
    # layout="wide",
    initial_sidebar_state="expanded"
)
st.title("🎓 Talk to My PhD")
st.subheader("Retrieval Augmented Generation: ask questions about my PhD thesis, grounded in the actual text.")

st.markdown("""**Stack**:
- **Chunking**: read & clean pdf, and chunk it with sentence-aware overlap (different sizes of chunks + page number). Saved in JSON.
- **Embedding**: sentence transformer and model all-MiniLM-L6-v2. Stored in FAISS index.
- **Retrieval**: search the FAISS index (same model) for the 5 most relevant chunks for a query.
- **Generation**: build a prompt with the query and the retrieved chunks, and call Mistral API to generate an answer with model ministral-3b-latest
- **Front end**: streamlit cloud. Added option to display pdf and jump to relevant page."""
            )


@st.cache_resource
def load_retriever():
    """getting the Retriever instance is expensive, so using the cache_resource trick"""
    return Retriever()

@st.cache_data
def render_pdf_page(page_number: int) -> bytes:
    """Render a 1-based page of the thesis to PNG bytes."""
    with pymupdf.open(PDF_FILE) as doc:
        return doc[page_number - 1].get_pixmap(dpi=130).tobytes("png")

@st.cache_data
def get_page_count() -> int:
    with pymupdf.open(PDF_FILE) as doc:
        return len(doc)

retriever = load_retriever()

# default value for pages. Remove?
if "selected_page" not in st.session_state:
    st.session_state.selected_page = 1
# default value for show_pdf, showing only if the button is clicked
if "show_pdf" not in st.session_state:
    st.session_state.show_pdf = False

query = st.text_input("Ask a question about my PhD thesis:",
                      placeholder="E.g. 'What is the default loss profile?' or 'How many detectors in the BLM system?'")

if query:
    with st.spinner("Searching thesis and generating answer..."):
        results = retriever.search(query, top_k=5)
        answer = generate_answer(query, results)

    st.subheader("Answer")
    st.write(answer)

    # default to first result's page only when the query changes, so navigation survives reruns
    if results and st.session_state.get("last_query") != query:
        st.session_state.last_query = query
        st.session_state.selected_page = results[0].get("page", 1)

    with st.expander("Sources used", expanded=True):
        for i, r in enumerate(results):
            col1, col2 = st.columns([4, 1]) # it's   always same file name, always same width: this way the button text is not truncated
            with col1:
                st.markdown(f"**{r['source']}**, page {r.get('page')} (distance: {r['distance']:.3f})")
                st.caption(r["text"][:300] + "...")
            with col2:
                if st.button("Jump to page", key=f"view_{i}"):
                    st.session_state.selected_page = r.get("page", 1)
                    st.session_state.show_pdf = True
                    

    if st.session_state.show_pdf:
        st.divider()
        with st.expander(f"📖 PDF — page {st.session_state.selected_page}", expanded=True):
            n_pages = get_page_count()
            page = max(1, min(int(st.session_state.selected_page), n_pages))
            st.session_state.selected_page = page

            def go(delta):
                st.session_state.selected_page = max(1, min(st.session_state.selected_page + delta, n_pages))

            c1, c2, c3, c4 = st.columns([1, 0.5, 1.5, 1], vertical_alignment="center")
            c1.button("◀ Previous", on_click=go, args=(-1,), disabled=page <= 1)
            c2.markdown("**Page**")
            c3.number_input("Page", 1, n_pages, key="selected_page", label_visibility="collapsed")
            c4.button("Next ▶", on_click=go, args=(1,), disabled=page >= n_pages)
            st.image(render_pdf_page(st.session_state.selected_page),
                     caption=f"Page {st.session_state.selected_page} / {n_pages}", width="stretch")
            with open(PDF_FILE, "rb") as f:
                st.download_button("Download full PDF", f, file_name=PDF_FILE.name, mime="application/pdf")

