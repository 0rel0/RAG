# Talk to My PhD 🎓

A Retrieval-Augmented Generation (RAG) app that lets you ask questions about my PhD thesis, with answers grounded in the actual text and clickable citations that jump to the exact PDF page.

https://amarsiliphdpdftest.streamlit.app

## Features

- Natural-language Q&A over a PDF document (thesis)
- Answers grounded in retrieved context, with source + page citations
- Click a citation to view the exact page, rendered inline, with full page navigation and PDF download
- Handles both English and French content

## Architecture

```
PDF → chunk (sentence-aware) → embed (MiniLM) → FAISS index
                                                      ↓
query → embed → FAISS search (top-5) → prompt → Mistral API → answer
```

| Stage | Tool |
|---|---|
| PDF parsing | PyMuPDF |
| Chunking | Sentence-aware, 2-sentence overlap |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector store | FAISS |
| LLM | Mistral API |
| Front end | Streamlit |

## Running locally

```bash
git clone <repo-url>
cd RAG
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your Mistral API key:
```bash
echo "MISTRAL_API_KEY=your_key_here" > .env
```

Run ingestion once (generates `data/processed/index.faiss` + `chunks.json`):
```bash
python src/ingest.py
```

Launch the app:
```bash
streamlit run app.py
```

## Notes

- PDF pages are rendered as images (not embedded natively) for reliable display on Streamlit Cloud.
- See [`Logbook.md`](Logbook.md) for detailed development notes and design decisions.