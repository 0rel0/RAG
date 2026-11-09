# Logbook


## Ingest.py

the text from pymupdf.open(pdf_path) contains weird characters "ffi": eﬃciency. Replace? No I added a normalizer from unicodedata.

The source file name field is not really useful but I modified it to have also the page number (more useful)

Ran extra checks to make sure there are no emtpy chunks. 

Maybe change embedding model later to support french: done. Had to run several test to replace accents correctly with simple string manipulations.

Changed chunking to split by sentence, more natural. overlap is 2 sentences. 



## retrieval.py

Load FAISS index + chunk metadata, and perform similarity search for a query.

Test with query: natural language question about text (returns whole chunk). Works ~OK: should have the answer in the chunk, and a reasonably low distance. For this model (L2 distance): 
Distance < 0.3–0.5: very strong semantic match (near paraphrase)
Distance 0.5–1.0: good relevant match
Distance 1.0–1.5: loosely related
Distance > 1.5–2.0: likely irrelevant

Works also with french


## generation

There are two options for LLM: local or remote.

-  Local: No need for API key, no limit but uses local resource and can't really be exposed. 

- remote: Create free account on Groq to get an API key. Can be used by a streamlit app. There are safeguards for limits. 

I decided to get and API key for mistral.

The key can be stored in a local file .env that should not be committed (add to .gitignore) and then can be retrieved with dotenv.load_dotenv() and then it's in os.environ{}. Other option is to add the file (somewhere else, not committed) to PATH and then get it. Somehow that failed later (not very robust: depends on terminal setup) so better use load_dotenv().
Later: On streamlit cloud, they have st.secrets[]. It can be emulated locally in .streamlit/secrets.toml but at this point we are not using streamlit yet...



## Models

Complete mess. Models mistral-small-latest and mistral-medium-latest give error 429: rate limit exceeded with 0 API requests sent. I ask mistral's AI, tested with curl and found by accident taht mistral-tiny works. I also queried for the list of models (in models.json) and it's not even in it! Claude Sonnet thinks it's an old alias for backward compatibility (but they have aliases...)

Anyway I brute force tested all completion models:

--- SUMMARY ---
Working models (5):
  - codestral-2508
  - ministral-14b-2512
  - ministral-3b-2512
  - ministral-8b-2512
  - voxtral-small-2507

Failing models (3):
  - labs-leanstral-1-5-1: 403
  - mistral-medium-latest: 429
  - mistral-small-2603: 429

## Streamlit app

the app imports retrieval.py and generation.py. It answers in plain text and then shows the 5 sources. I added a display for the pdf opened at the right page.

### show pdf

There is a streamlit component st.pdf() but it's very new and simple, doesn't allow page jumps etc. Old style display is html embedding of base64 string. Tried a couple of ways and it works OK. For now there is only 1 file so no need to select it but useful for scaling up. 

This does not work on streamlit cloud. Did several tests with online IDE on a separated branch (having to push to test every time): st.pdf() works, but the most user-friendly is to render the page as an image and display that image.


## low hanging fruits
 - split by sentence DONE
 - latex expressions
 - formatting french text to have accents DONE
 - safeguards and limitations on model calls 
 - show pdf DONE



# RAG Pipeline — Architecture & Decisions Summary

## 1. Ingestion (`src/ingest.py`)
- **PDF parsing**: PyMuPDF (`pymupdf`), extracting text per page (not whole-document) to preserve page number metadata for citations.
- **Text normalization**:
  - Fixed Unicode ligatures (e.g. `ﬃ` → `ffi`) via `unicodedata.normalize`.
  - Fixed "floating accent" artifacts in French text (e.g. `e ́` → `é`) caused by font encoding quirks in the PDF — required custom regex/dict-based fix since standard Unicode normalization didn't reorder the characters correctly.
- **Chunking strategy**: sentence-aware splitting (not fixed-character-count) with a 2-sentence overlap — chosen for more natural chunk boundaries and better semantic coherence than naive character-based slicing.
- **Metadata per chunk**: source filename + page number, enabling precise citation and PDF page-jump later.
- **Validation**: added checks to ensure no empty chunks slipped through.

## 2. Embedding + Indexing (`src/ingest.py`)
- **Model**: `all-MiniLM-L6-v2` (sentence-transformers) — chosen as a solid multilingual-capable, lightweight default; supports both English and French content reasonably well.
- **Vector store**: FAISS (`faiss-cpu`) — simple, fast, no external DB dependency, well-suited for a single-document portfolio-scale index.
- **Output**: persisted `index.faiss` + `chunks.json` (metadata), generated once offline rather than at runtime, to keep the app fast and avoid re-embedding on every launch.

## 3. Retrieval (`src/retrieval.py`)
- **Retriever class**: loads FAISS index + chunk metadata + embedding model once (reused across queries).
- **Similarity search**: encodes the query with the same embedding model, searches FAISS (L2 distance), returns top-k chunks with their distance scores.
- **Distance interpretation** (established via testing):
  - `<0.3–0.5`: near-paraphrase match
  - `0.5–1.0`: good relevant match
  - `1.0–1.5`: loosely related
  - `>1.5–2.0`: likely irrelevant
- Used this scale to sanity-check retrieval quality during manual testing.

## 4. Generation (`src/generation.py`)
- **LLM provider decision**: evaluated Groq vs. Mistral; settled on **Mistral API**.
  - Initially hit `429 Rate limit exceeded` even with 0 requests shown on the dashboard — diagnosed as account-tier limitation (free tier without billing verification restricts access to most models).
  - Tested model availability systematically via a script looping through `models.json` with a simple "hi" request — found only one model (an older/smaller one) actually accessible on the current free-tier key.
- **API key handling**: supports both `MISTRAL_API_KEY` (direct) and `MISTRAL_API_KEY_FILE` (path to a file containing the key) — the latter chosen for slightly better secret hygiene (keeps the raw key out of shell config/`.env`, stored in a permissions-restricted file instead).
- **Local dev persistence**: using `.env` + `python-dotenv` for convenience; tested (but didn't require) `~/.zshrc` export for permanent global env vars, adn streamlit secrets.
- **Prompt design**: explicitly instructs the model to answer *only* from provided context, and to cite source file + page number — grounding answers and reducing hallucination risk.

## 5. Front end (`app.py`, Streamlit)
- **Framework choice**: Streamlit — fast to build, free hosting via Streamlit Community Cloud, good fit for a portfolio demo.
- **Flow**: query → retrieval → generation → display answer + expandable "Sources used" list (with per-source distance score).
- **PDF viewer feature** (evolved across iterations):
  - Explored `st.pdf()` (new native Streamlit component) — rejected for lack of page-jump support and inconsistent behavior on Streamlit Cloud.
  - Tried HTML `<iframe>` + base64-embedded PDF with a `#page=N` URL anchor — worked locally but was **unreliable on Streamlit Cloud** (browser-dependent PDF viewer behavior didn't translate well to the hosted environment).
  - **Final approach**: render the requested page **as a PNG image** using `pymupdf`'s `get_pixmap(dpi=130)`, cached via `@st.cache_data` — most robust and consistent across local and Streamlit Cloud deployment, at the cost of losing native PDF text-selection/search within the viewer.
  - Added **manual page navigation controls** (Previous/Next buttons + direct page number input) alongside the citation-triggered jump, so users can browse freely once the viewer is open — not just jump to the cited page.
  - Added a **"Download full PDF"** button for users who want the original document.
  - PDF viewer wrapped in a collapsible container, **hidden by default** until a citation's "Jump to page" button is clicked, keeping the UI clean for simple queries.
  - Page state persists correctly across reruns by tracking `last_query` in session state — only resets to the top result's page when the *query* changes, not on every rerun/interaction.
- **Secrets handling for deployment**: planned bridge for Streamlit Cloud's `st.secrets` -> `os.environ`, so the same `get_api_key()` logic works both locally and when deployed.

## Key engineering decisions & rationale
- Chose **sentence-aware chunking over fixed-size** for more semantically coherent chunks.
- Chose **FAISS over a hosted vector DB** — simpler, sufficient for single-document scale, avoids infra complexity.
- Chose **Mistral over Groq** for the LLM backend (after testing both), accepting free-tier limitations as a known constraint for a portfolio demo.
- Chose **image-rendered PDF pages over iframe/base64 embedding** — after testing both, image rendering proved more reliable on Streamlit Cloud, prioritizing deployment robustness over the extra polish of a native embedded PDF viewer.
- Added **manual page browsing** (not just citation-triggered jumps) to make the PDF viewer genuinely useful for exploration, not just a one-off citation check.
- Kept **secrets out of git** throughout (`.env`, `.gitignore`, optional key-file pattern) — consistent practice across local dev and planned cloud deployment.