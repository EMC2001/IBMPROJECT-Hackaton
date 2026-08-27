# ASTRID Astronaut Mission Copilot — AI/RAG Foundation Plan

## Status: PHASE 1 COMPLETE — Awaiting frontend teammate schema approval before Phase 2

---

## Decisions Log

The following open questions have been answered and are now reflected throughout this plan:

| # | Question | Decision |
|---|---|---|
| 1 | IBM Cloud account / WATSONX_PROJECT_ID | ✅ Resolved — WML instance associated via API; credentials verified |
| 2 | Granite model | `ibm/granite-4-h-small` — confirmed available and responding on WML Lite (us-south) |
| 3 | NASA/ISS documents | No PDFs yet — Phase 2 includes a curated list of publicly available NASA documents with download sources |
| 4 | Embedding model | `ibm/slate-30m-english-rtrvr-v2` (IBM, confirmed available) + `all-MiniLM-L6-v2` as local dev fallback |
| 5 | ASTRIDResponse schema | **PENDING** — frontend teammate must approve before Phase 1 is considered complete |
| 6 | Conversation memory | Include from the start — lightweight conversation history store; not the primary focus (voice teammate owns conversational UX) |
| 7 | Deployment target | Local laptop for now; architecture must be IBM Cloud Code Engine-ready (env-var driven, no hardcoded localhost) |
| 8 | Voice teammate query format | Plain text `message` string — confirmed compatible with `POST /api/v1/query` |
| 9 | Internal API auth | Open / no auth for v1 (plain text); add shared API key before any hosted deployment |
| 10 | Chunk-size QA | Shared team responsibility — all four teammates run retrieval QA tests |

---

## Top-Level Overview

**Goal**: Build the AI/RAG knowledge and reasoning layer for an AI Astronaut & Mission Control Copilot ("ASTRID") as part of IBM's AI Builders Challenge.

**Scope**: This plan covers only the AI/RAG backend responsibility owned by the AI/RAG Engineer. It does not cover frontend UI, voice transcription, or live telemetry streaming (though the architecture must accommodate them as future additions).

**Approach**:
- Python backend using FastAPI
- IBM watsonx.ai Python SDK (`ibm-watsonx-ai`) to interact with IBM Granite
- IBM Granite Embedding (`ibm/slate-30m-english-rtrvr-v2`) for embeddings; `all-MiniLM-L6-v2` as zero-cost local dev fallback
- `ibm/granite-3-3-8b-instruct` as the generation model
- ChromaDB as the local vector store (zero-infrastructure, file-backed, cloud-replaceable)
- Custom lightweight RAG pipeline (no LangChain or LlamaIndex — justified in Technology Decisions)
- FastAPI for the API layer exposed to all teammates
- `pdfplumber` for PDF text extraction
- SQLite for conversation history and feedback/evaluation storage
- A mock layer so development can proceed before IBM credentials are obtained

**Repository root for all new work**: `IBMPROJECT-Hackaton/`

---

## Architecture Overview

```
NASA/ISS PDF Documents
        │
        ▼
┌─────────────────────┐
│  Ingestion Pipeline  │  (offline, run once / on new docs)
│  - PDF extraction    │
│  - Cleaning          │
│  - Chunking          │
│  - Metadata tagging  │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Embedding Model   │  (IBM Granite Embedding or MiniLM fallback)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Vector Store      │  (ChromaDB, file-backed)
│   + Metadata index  │
└────────┬────────────┘
         │ semantic search (top-k)
         ▼
┌─────────────────────┐
│  Retrieval Layer    │
│  - Semantic search  │
│  - Score threshold  │
│  - Source dedup     │
│  - Optional rerank  │
└────────┬────────────┘
         │ retrieved chunks + metadata
         ▼
┌──────────────────────────┐
│  Conversation History    │  (SQLite — last N turns injected into prompt)
└────────┬─────────────────┘
         │ prior context
         ▼
┌─────────────────────┐
│  Prompt Builder     │  assembles system prompt + history + context + user query
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  IBM Granite        │  ibm/granite-4-h-small via watsonx.ai SDK (/ml/v1/text/chat)
│  Structured output  │
└────────┬────────────┘
         │ raw JSON string
         ▼
┌─────────────────────┐
│  Response Validator │  parses + validates JSON schema
└────────┬────────────┘
         │ validated ASTRIDResponse object
         ▼
┌─────────────────────┐
│  FastAPI endpoint   │  served to all three teammates
└─────────────────────┘

[Future addition — no implementation now]
Spacecraft Telemetry → Mission Context Injector → same pipeline above
```

### Hallucination Prevention Design

The prompt builder will instruct Granite with a strict system prompt that:
1. Only use information contained in the provided context blocks.
2. If the context does not contain sufficient information, respond with `"confidence": "insufficient"` and an explanation — do NOT invent procedures.
3. Distinguish among three grounding levels (encoded in the `confidence` field):
   - `"high"` — directly stated in retrieved documentation
   - `"medium"` — reasonable interpretation of retrieved documentation
   - `"insufficient"` — documentation does not contain enough information

### Conversation Memory Design

- Each `conversation_id` maps to a sequence of `(user_message, astrid_response_summary)` turns stored in SQLite.
- The prompt builder injects the last **3 turns** of history as additional context — enough for follow-up questions without exceeding token limits.
- The Voice/Agent teammate owns the conversational UX layer; ASTRID's backend simply maintains the factual history for grounding continuity.
- History is **never used to override retrieved documentation** — it only helps Granite understand what was discussed previously.

---

## Technology Decisions

| Technology | Recommended Choice | Reason | Alternative |
|---|---|---|---|
| Language | Python 3.11 | IBM watsonx.ai SDK is Python-native; strong NLP ecosystem | Node.js (watsonx Node SDK less mature for RAG) |
| Web framework | FastAPI | Async, auto OpenAPI docs, Pydantic validation, widely used in AI backends | Flask (simpler but no async or auto validation) |
| IBM LLM access | `ibm-watsonx-ai` Python SDK + `/ml/v1/text/chat` | Official SDK; **use chat endpoint** — `/ml/v1/text/generation` is deprecated | Direct REST calls |
| Granite model | `ibm/granite-4-h-small` | Confirmed available on WML Lite (us-south); current small instruct model — **locked in** | `meta-llama/llama-3-3-70b-instruct` (also available, larger) |
| Embedding model | `ibm/slate-30m-english-rtrvr-v2` (primary) + `all-MiniLM-L6-v2` (local fallback) | Confirmed available on WML; retrieval-optimised; free local fallback — **locked in** | OpenAI `text-embedding-3-small` (external cost) |
| Reranker | `cross-encoder/ms-marco-minilm-l-12-v2` | Confirmed available on watsonx.ai — disabled until Phase 4 QA | None (skip if retrieval precision is sufficient) |
| Vector store | ChromaDB (local, file-backed) | Zero infrastructure, persistent, Python-native, trivially replaceable for cloud | Pinecone (needs account), pgvector (needs Postgres), Milvus (heavy) |
| RAG framework | Custom lightweight (no LangChain/LlamaIndex) | Full control over prompts, chunking, metadata; LangChain hides hallucination-critical logic | LangChain (faster to prototype but harder to control and debug) |
| PDF extraction | `pdfplumber` | Best text + positional extraction from PDFs; handles columns and tables | `pymupdf` (faster but more complex API) |
| Text chunking | Custom sliding window with overlap | Full control over chunk size and overlap; allows section-aware splitting | LangChain `RecursiveCharacterTextSplitter` (pulls in whole framework) |
| Data validation | Pydantic v2 | Used by FastAPI natively; validates request/response schemas strictly | dataclasses (less powerful) |
| Conversation + feedback storage | SQLite via `aiosqlite` | Zero infrastructure; persistent; queryable; sufficient for hackathon scale | PostgreSQL (overkill for hackathon) |
| Configuration | `python-dotenv` + `.env` file | Standard practice; keeps secrets out of code; env-var driven = cloud-ready | Hardcoded (never acceptable) |
| Testing | `pytest` + `pytest-asyncio` | Standard Python testing; async support for FastAPI routes | unittest (more verbose) |
| API docs | FastAPI auto-generated OpenAPI at `/docs` | Free, always in sync with code | Separate Swagger file (manual maintenance) |
| Mock layer | Simple mock module returning fixture responses | Allows teammates to integrate before IBM credentials are ready | None (blocks team integration) |
| API auth (v1) | None — open | Hackathon v1; plain text for ease of integration — **add shared key before any hosted deployment** | JWT, API key header |

---

## Proposed Project Structure

```
IBMPROJECT-Hackaton/
├── README.md
├── .env.example                    # Template for environment variables (committed)
├── .env                            # Actual credentials (NEVER committed)
├── .gitignore
├── requirements.txt                # Pinned Python dependencies
│
├── backend/
│   ├── main.py                     # FastAPI app entry point + CORS middleware
│   ├── config.py                   # Settings loaded from .env via pydantic-settings
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py               # All FastAPI route definitions
│   │   └── schemas.py              # Pydantic request/response models (ASTRIDResponse etc.)
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   ├── pdf_extractor.py    # pdfplumber text + page extraction
│   │   │   ├── cleaner.py          # Text normalization, whitespace, noise removal
│   │   │   ├── chunker.py          # Sliding window chunker with overlap
│   │   │   └── metadata_builder.py # Builds chunk metadata dicts
│   │   │
│   │   ├── embeddings/
│   │   │   ├── __init__.py
│   │   │   └── embedder.py         # EmbedderInterface + WatsonxEmbedder + LocalEmbedder
│   │   │
│   │   ├── vector_store/
│   │   │   ├── __init__.py
│   │   │   └── chroma_store.py     # ChromaDB wrapper (upsert, query, delete)
│   │   │
│   │   ├── retrieval/
│   │   │   ├── __init__.py
│   │   │   └── retriever.py        # Semantic search, threshold filtering, dedup
│   │   │
│   │   ├── generation/
│   │   │   ├── __init__.py
│   │   │   ├── prompt_builder.py   # Assembles system + history + context + user prompt
│   │   │   └── granite_client.py   # watsonx.ai SDK wrapper for Granite calls
│   │   │
│   │   ├── citations/
│   │   │   ├── __init__.py
│   │   │   └── citation_builder.py # Extracts source metadata from retrieved chunks
│   │   │
│   │   └── pipeline.py             # Orchestrates the full RAG flow end-to-end
│   │
│   ├── conversation/
│   │   ├── __init__.py
│   │   └── history_store.py        # SQLite: store/retrieve last N turns per conversation_id
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── feedback_store.py       # SQLite async write/read for user feedback
│   │   └── evaluator.py            # Offline retrieval + answer quality metrics
│   │
│   └── mocks/
│       ├── __init__.py
│       └── mock_pipeline.py        # Returns fixture responses without IBM services
│
├── data/
│   ├── raw/                        # Original PDFs (gitignored if large)
│   ├── processed/                  # Extracted text + metadata JSONL (committable)
│   └── chroma_db/                  # ChromaDB persistent store (gitignored)
│
├── scripts/
│   ├── ingest.py                   # CLI: python scripts/ingest.py --doc path/to/doc.pdf
│   └── download_nasa_docs.py       # CLI: downloads curated NASA/ISS public PDFs
│
└── tests/
    ├── __init__.py
    ├── fixtures/                   # Small sample PDF + pre-built ChromaDB for tests
    ├── test_pdf_extractor.py
    ├── test_chunker.py
    ├── test_retriever.py
    ├── test_pipeline.py
    ├── test_conversation.py
    └── test_api.py
```

---

## API Contract

### POST `/api/v1/query`

**Request** (from Frontend, Voice, or Mission Systems teammate):
```json
{
  "message": "Oxygen pressure dropped by 4% in Module 2. What is the appropriate procedure?",
  "conversation_id": "optional-uuid-for-multi-turn-context"
}
```

> **Voice teammate note**: Send the transcribed text as `message`. The same endpoint handles voice and text queries identically. If no `conversation_id` is supplied, a new one is generated and returned.

**Response**:
```json
{
  "diagnosis": "Possible O2 partial pressure drop in Module 2 — consistent with slow leak or sensor drift.",
  "severity": "HIGH",
  "summary": "The ISS Emergency Procedures manual specifies a 3-step response for cabin O2 pressure loss above 2%.",
  "procedure": [
    { "step": 1, "instruction": "Don oxygen mask if cabin O2 drops below 19.5%." },
    { "step": 2, "instruction": "Isolate Module 2 by closing Node 1 hatch." },
    { "step": 3, "instruction": "Contact Mission Control via CAPCOM channel." }
  ],
  "warnings": [
    "Do not attempt manual valve adjustment without Mission Control authorization."
  ],
  "sources": [
    {
      "document": "ISS Emergency Procedures Manual",
      "section": "Section 4.2 — Cabin Atmosphere Loss",
      "page": "47",
      "relevance_score": 0.91
    }
  ],
  "confidence": "high",
  "needs_clarification": false,
  "conversation_id": "uuid-here"
}
```

> ⚠️ **Schema PENDING frontend teammate approval.** Do not finalize field names until confirmed.

**Insufficient documentation case**:
```json
{
  "diagnosis": null,
  "severity": "UNKNOWN",
  "summary": "I couldn't find sufficient verified information in the available mission documentation to provide a reliable procedure.",
  "procedure": [],
  "warnings": [],
  "sources": [],
  "confidence": "insufficient",
  "needs_clarification": true,
  "conversation_id": "uuid-here"
}
```

---

### POST `/api/v1/telemetry` *(stub — not implemented in Phase 1)*

**Request** (from Mission Systems teammate — future):
```json
{
  "oxygen_pressure": 96,
  "module": "Module 2",
  "temperature": 21.4,
  "co2": 0.42
}
```
Response will match the same ASTRID response schema above.

---

### POST `/api/v1/feedback`

**Request** (called by Frontend after user rates a response):
```json
{
  "conversation_id": "uuid-here",
  "rating": "inaccurate",
  "reason": "incorrect_procedure"
}
```

**Response**: `{ "status": "recorded" }`

**Valid `rating` values**: `"accurate"`, `"inaccurate"`

**Valid `reason` values** (optional): `"incorrect_procedure"`, `"incorrect_diagnosis"`, `"missing_information"`, `"missing_warning"`, `"incorrect_citation"`, `"other"`

---

### GET `/api/v1/health`

**Response**:
```json
{
  "status": "ok",
  "vector_store": "connected",
  "llm": "connected",
  "mock_mode": false
}
```

---

## Implementation Phases

### Phase 0 — IBM watsonx.ai Account Setup *(prerequisite — do this before Phase 1)*
**Intent**: Obtain the IBM watsonx.ai credentials needed to call Granite and the Granite Embedding model. This is a one-time setup task, not a code task.

**Expected Outcomes**:
- You have a valid `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, and `WATSONX_URL`
- You can run a `curl` test that successfully calls the Granite model
- Credentials are stored in `.env` (never committed)

**Step-by-step setup**:
1. Go to [https://cloud.ibm.com](https://cloud.ibm.com) and create a free IBM Cloud account (or log in if you already have one)
2. From the IBM Cloud dashboard, search for **"watsonx.ai"** and provision a watsonx.ai instance (the Lite/free tier is sufficient for development)
3. Once provisioned, open the watsonx.ai console at [https://dataplatform.cloud.ibm.com](https://dataplatform.cloud.ibm.com)
4. Create a new **Project**: click "New project" → give it a name (e.g., `astrid-hackathon`) → click "Create"
5. After the project is created, open it and go to **Manage → General** — copy the **Project ID** (a UUID). This is your `WATSONX_PROJECT_ID`
6. Go back to IBM Cloud → **Manage → Access (IAM) → API keys** → click "Create an IBM Cloud API key" → give it a name → copy the key. This is your `WATSONX_API_KEY`
7. Your `WATSONX_URL` is region-based. For US South (default): `https://us-south.ml.cloud.ibm.com`
8. Verify access with this curl command (replace the placeholders):
   ```bash
   curl -X POST \
     "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2023-05-29" \
     -H "Authorization: Bearer $(curl -s -X POST 'https://iam.cloud.ibm.com/identity/token' \
       -H 'Content-Type: application/x-www-form-urlencoded' \
       -d 'grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey=YOUR_API_KEY' \
       | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')" \
     -H "Content-Type: application/json" \
     -d '{
       "model_id": "ibm/granite-3-3-8b-instruct",
       "project_id": "YOUR_PROJECT_ID",
       "input": "Hello, respond with OK.",
       "parameters": {"max_new_tokens": 10}
     }'
   ```
9. If you get a JSON response with `"generated_text"`, credentials are working. Add them to `.env`

**Status**: `[ ] pending`

---

### Phase 1 — Foundation
**Intent**: Establish project skeleton, configuration system, and mock pipeline so all teammates can integrate immediately — before IBM credentials or PDFs are ready.

**Expected Outcomes**:
- `IBMPROJECT-Hackaton/` has a working FastAPI app
- `POST /api/v1/query` returns a mock ASTRID response
- `GET /api/v1/health` returns status
- `.env.example` documents all required environment variables
- `requirements.txt` is present and installable
- Mock mode is toggled by `MOCK_MODE=true` in `.env`
- ⚠️ Schema confirmed with frontend teammate before marking complete

**Todo List**:
1. Create `requirements.txt` with: `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `python-dotenv`, `chromadb`, `pdfplumber`, `sentence-transformers`, `ibm-watsonx-ai`, `aiosqlite`, `pytest`, `pytest-asyncio`, `httpx`
2. Create `backend/config.py` — load all settings from `.env` using `pydantic-settings`; include `MOCK_MODE: bool = True` default (safe default for new installs)
3. Create `backend/api/schemas.py` — define `QueryRequest`, `ASTRIDResponse`, `ProcedureStep`, `SourceCitation`, `TelemetryRequest`, `FeedbackRequest` as Pydantic models
4. Create `backend/mocks/mock_pipeline.py` — returns a hardcoded fixture `ASTRIDResponse` demonstrating all fields
5. Create `backend/api/routes.py` — wire `POST /api/v1/query`, `GET /api/v1/health`, `POST /api/v1/feedback`
6. Create `backend/main.py` — create FastAPI app, include routes, add CORS middleware with `CORS_ORIGINS` from config
7. Create `.env.example` with all variable names and inline descriptions
8. Create `.gitignore` — exclude `.env`, `data/raw/`, `data/chroma_db/`, `__pycache__/`, `*.pkl`, `.pytest_cache/`
9. Share the `ASTRIDResponse` schema from `schemas.py` with the frontend teammate for approval
10. Verify: `uvicorn backend.main:app --reload` starts; `/docs` shows OpenAPI; `POST /api/v1/query` returns mock response

**Status**: `[x] done` — code implemented and all endpoint tests passing

---

### Phase 2 — Document Ingestion Pipeline
**Intent**: Source the NASA/ISS reference documents and build the offline pipeline that converts them into clean, chunked text with metadata.

**Expected Outcomes**:
- Curated set of NASA/ISS PDFs downloaded to `data/raw/`
- `scripts/ingest.py` processes any PDF and writes chunks to `data/processed/`
- Each chunk is a JSON object with text + all required metadata fields
- Pipeline handles multi-page PDFs without crashing

**Curated NASA/ISS Public Documents**

The following publicly available documents are recommended as the initial knowledge base. All are freely downloadable from official NASA sources:

| Document | Description | URL |
|---|---|---|
| ISS Crew Safety Handbook | Emergency procedures, crew safety protocols | https://www.nasa.gov/wp-content/uploads/2023/01/iss_crewsafety.pdf |
| NASA-STD-3001 Vol. 1 — Crew Health | Crew health standards, atmospheric requirements | https://www.nasa.gov/wp-content/uploads/2019/03/nasa-std-3001-vol-1-rev-b.pdf |
| NASA-STD-3001 Vol. 2 — Human Factors | Workspace design, operational constraints | https://www.nasa.gov/wp-content/uploads/2019/03/nasa-std-3001-vol2b.pdf |
| ISS Emergency Procedures Overview (OICP) | Publicly released ISS emergency overview | https://www.nasa.gov/wp-content/uploads/2023/01/np-2012-02-003-jsc-iss-guide-2013-508.pdf |
| Constellation Program Human Integration Design Handbook (HIDH) | Habitat design and emergency reference | https://ston.jsc.nasa.gov/collections/TRS/_techrep/CR-2010-216134.pdf |
| NASA Life Sciences Data Archive Glossary | Standard terminology for atmosphere, physiology | https://lsda.jsc.nasa.gov/books/nasa/19930013870.pdf |

> **Note**: URLs should be verified before ingestion — NASA periodically reorganizes web assets. Use `scripts/download_nasa_docs.py` to automate the download. If a URL has changed, search [https://ntrs.nasa.gov](https://ntrs.nasa.gov) (NASA Technical Reports Server) or [https://www.nasa.gov/technical-reports-server](https://www.nasa.gov/technical-reports-server) for the document title.

**Todo List**:
1. Create `scripts/download_nasa_docs.py` — reads a list of (title, url) pairs, downloads each to `data/raw/<slug>.pdf`, skips already-downloaded files
2. Implement `backend/rag/ingestion/pdf_extractor.py` — use `pdfplumber` to extract text page by page, preserving page numbers
3. Implement `backend/rag/ingestion/cleaner.py` — normalize whitespace, remove repeated headers/footers, fix hyphenated line breaks
4. Implement `backend/rag/ingestion/chunker.py` — sliding window chunker: configurable `chunk_size` (default 512 tokens), `overlap` (default 64 tokens), split on sentence boundaries where possible
5. Implement `backend/rag/ingestion/metadata_builder.py` — assign `document_id`, `document_title`, `page`, `chunk_index`; detect section headers via regex (all-caps lines or `1.2.3`-style numbered headings)
6. Implement `scripts/ingest.py` — CLI: `python scripts/ingest.py --doc data/raw/iss_crewsafety.pdf --title "ISS Crew Safety Handbook"` — wires extractor → cleaner → chunker → metadata builder → writes `data/processed/<doc_id>.jsonl`
7. Write `tests/test_pdf_extractor.py` and `tests/test_chunker.py` using a small sample PDF fixture in `tests/fixtures/`
8. Run ingestion on all downloaded NASA documents; review output JSONL for quality

**Metadata fields per chunk**:
- `document_id` (slug from filename)
- `document_title` (CLI argument or first-page detection)
- `page` (integer)
- `chunk_index` (integer within document)
- `section` (best-effort heading detection)
- `char_count`
- `source_path`

**Status**: `[ ] pending`

---

### Phase 3 — Embeddings and Vector Store
**Intent**: Embed processed chunks and store them in ChromaDB so semantic retrieval becomes possible.

**Expected Outcomes**:
- `embedder.py` works with IBM Granite Embedding when credentials are present, and `all-MiniLM-L6-v2` locally when not
- `chroma_store.py` can upsert chunks and run similarity queries
- `scripts/ingest.py` extended to also embed and upsert to ChromaDB

**Todo List**:
1. Implement `backend/rag/embeddings/embedder.py`:
   - `EmbedderInterface` abstract base with `embed_texts(texts: list[str]) -> list[list[float]]`
   - `WatsonxEmbedder` — uses `ibm-watsonx-ai` SDK with model `ibm/slate-30m-english-rtrvr-v2`
   - `LocalEmbedder` — uses `sentence-transformers` with `all-MiniLM-L6-v2`
   - `get_embedder(config) -> EmbedderInterface` — returns `WatsonxEmbedder` if credentials present, else `LocalEmbedder`
2. Implement `backend/rag/vector_store/chroma_store.py`:
   - Persistent ChromaDB client pointing to `data/chroma_db/`
   - `upsert_chunks(chunks: list[dict], embeddings: list[list[float]])`
   - `query(embedding: list[float], top_k: int, filters: dict | None) -> list[dict]`
   - Document ChromaDB collection schema at top of file
3. Extend `scripts/ingest.py` — after writing JSONL, embed all chunks in batches of 32 and upsert to ChromaDB
4. Write a smoke test: insert 3 dummy chunks, query for the closest one, assert correct result

**Status**: `[ ] pending`

---

### Phase 4 — Retrieval Layer
**Intent**: Build the retrieval module that converts a user query into relevant document chunks with confidence scores.

**Expected Outcomes**:
- `retriever.py` accepts a query string and returns a ranked, filtered, deduplicated list of chunks
- Semantic variation is handled correctly (e.g., "losing oxygen" retrieves "O2 partial pressure" chunks)
- Chunks below relevance threshold are dropped; empty result signals "insufficient documentation"

**Todo List**:
1. Implement `backend/rag/retrieval/retriever.py`:
   - `retrieve(query: str, top_k: int = 5, score_threshold: float = 0.35) -> list[RetrievedChunk]`
   - Embed query → query ChromaDB for `top_k * 2` candidates → filter by threshold → deduplicate adjacent same-document chunks → return top-k sorted by score
   - Empty list return = "insufficient documentation" signal to pipeline
2. Add `RetrievedChunk` Pydantic model: `text`, `score`, `document_id`, `document_title`, `page`, `section`
3. Write `tests/test_retriever.py` — pre-loaded ChromaDB fixture, assert correct document is top result for known query
4. Manual QA by all teammates: each person runs 3 queries and reviews returned chunks

**Note on reranking**: A cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) can improve precision but adds latency. Include a disabled hook in `retriever.py` and only enable after Phase 4 QA if retrieval precision is unsatisfactory.

**Status**: `[ ] pending`

---

### Phase 5 — IBM Granite Generation
**Intent**: Build the Granite client and prompt builder that convert retrieved chunks + conversation history into a structured ASTRID response.

**Expected Outcomes**:
- `granite_client.py` calls Granite via watsonx.ai and returns raw text
- `prompt_builder.py` enforces grounding, injects conversation history, and requests structured JSON output
- Granite returns valid JSON matching `ASTRIDResponse`
- When no chunks are available, Granite returns `confidence: "insufficient"`

**Todo List**:
1. Implement `backend/rag/generation/granite_client.py`:
   - Auth using `ibm-watsonx-ai` SDK with `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`
   - `generate(prompt: str, max_tokens: int = 1024) -> str`
   - Model ID from config: default `ibm/granite-3-3-8b-instruct`
   - In mock mode: return a hardcoded fixture JSON string
2. Implement `backend/rag/generation/prompt_builder.py`:
   - System prompt: strict grounding instructions, JSON-only output, no invented procedures
   - History section: last 3 turns from `history_store` (user message + ASTRID summary only — not full JSON)
   - Context section: numbered `[Source N]` blocks with chunk text
   - User query section
   - Expected JSON schema embedded as a comment block
3. Write the system prompt with extreme care — this is the most hallucination-critical component
4. Write `tests/test_pipeline.py` — mock Granite client, assert known query + known chunks → valid `ASTRIDResponse`

**System Prompt Design Principles**:
- "You are ASTRID. Answer only using the provided context blocks. Do not invent, extrapolate, or assume procedures that are not explicitly stated."
- "If the context does not contain sufficient information, set `confidence` to `insufficient` and explain what is missing."
- "Return JSON only. No preamble. No explanation outside the JSON object."
- Embed the full `ASTRIDResponse` JSON schema in the prompt as a reference

**Status**: `[ ] pending`

---

### Phase 6 — Citations
**Intent**: Ensure every response carries traceable source references derived from retrieval metadata — never from model generation.

**Expected Outcomes**:
- Every `sources` entry maps to an actual retrieved chunk
- `sources` in the response is always overridden by `citation_builder` output, not by Granite's text
- Citations include document name, section, page, and relevance score

**Todo List**:
1. Implement `backend/rag/citations/citation_builder.py`:
   - `build_citations(retrieved_chunks: list[RetrievedChunk]) -> list[SourceCitation]`
   - Maps chunk metadata → `SourceCitation(document, section, page, relevance_score)`
2. Wire into `pipeline.py`: citations are built from retrieval results and **injected into the final response after Granite generates** — Granite's own `sources` field is discarded
3. In `prompt_builder.py`: reference context blocks as `[Source 1]`, `[Source 2]` so Granite can cite them in prose — but the backend replaces the `sources` array with real metadata
4. Test: assert `response.sources` equals `citation_builder` output, not what Granite wrote

**Status**: `[ ] pending`

---

### Phase 7 — Conversation History
**Intent**: Implement the lightweight conversation history store so ASTRID can maintain multi-turn context without re-querying old documents.

**Expected Outcomes**:
- Each `conversation_id` has a stored history of the last N turns
- `prompt_builder.py` injects history into the prompt
- New `conversation_id` is generated server-side when not supplied by the caller

**Todo List**:
1. Implement `backend/conversation/history_store.py`:
   - SQLite table: `conversation_history(id, conversation_id, role, content, timestamp)`
   - `add_turn(conversation_id, user_message, astrid_summary)` async
   - `get_history(conversation_id, max_turns: int = 3) -> list[dict]` async
2. Wire into `pipeline.py`: before building prompt, fetch last 3 turns; after generating response, store the new turn
3. Generate `conversation_id` (UUID4) server-side if not supplied in the request; return it in the response
4. Write `tests/test_conversation.py` — write 5 turns, retrieve last 3, assert correct ordering

**Status**: `[ ] pending`

---

### Phase 8 — Full Pipeline Integration
**Intent**: Wire all phases together into `pipeline.py` and expose through the real FastAPI `/query` endpoint.

**Expected Outcomes**:
- `POST /api/v1/query` triggers the full RAG pipeline end-to-end
- Response schema is valid for both found-docs and insufficient-docs cases
- Mock mode still works when `MOCK_MODE=true`
- All teammates can call the API and get grounded, structured responses

**Todo List**:
1. Implement `backend/rag/pipeline.py`:
   - `run_query(message: str, conversation_id: str | None) -> ASTRIDResponse`
   - Step 1: Resolve/generate `conversation_id`
   - Step 2: Retrieve chunks from ChromaDB
   - Step 3: If empty → return insufficient response (skip Granite call)
   - Step 4: Build citations from retrieved chunks
   - Step 5: Fetch conversation history
   - Step 6: Build prompt (history + context + query)
   - Step 7: Call Granite
   - Step 8: Parse and validate JSON response
   - Step 9: Override `sources` with `citation_builder` output
   - Step 10: Store turn in conversation history
   - Step 11: Return `ASTRIDResponse`
2. Update `backend/api/routes.py` — swap mock pipeline for real pipeline (keep mock toggle)
3. Run full end-to-end: ingest one NASA document, start server, query via `/docs`, inspect response
4. Write `tests/test_api.py` — integration test using `httpx.AsyncClient` in test mode

**Status**: `[ ] pending`

---

### Phase 9 — Evaluation Framework
**Intent**: Build the evaluation layer so the team can measure retrieval quality, answer quality, and hallucination risk.

**Expected Outcomes**:
- User feedback is stored to SQLite on every `POST /api/v1/feedback` call
- Offline evaluator can score (query, expected_source) pairs
- Simple hallucination check compares model output to retrieved chunks

**Todo List**:
1. Implement `backend/evaluation/feedback_store.py`:
   - SQLite table: `feedback(id, conversation_id, rating, reason, timestamp)`
   - `record_feedback(conversation_id, rating, reason)` async
   - `get_feedback_summary()` returns counts by rating/reason
2. Wire `POST /api/v1/feedback` to `feedback_store.record_feedback()`
3. Implement `backend/evaluation/evaluator.py`:
   - `evaluate_retrieval(queries: list[dict]) -> dict` — for each (query, expected_doc_id), verify expected doc appears in top-k
   - `evaluate_answer(response: ASTRIDResponse, retrieved_chunks: list[RetrievedChunk]) -> dict` — n-gram overlap check: verify procedure step phrases appear in retrieved chunks
4. Write evaluation dataset: 5–10 (query, expected_doc) pairs from real NASA documents
5. **All four teammates run the evaluation dataset** and document results in `tests/evaluation_results.md`

**Status**: `[ ] pending`

---

### Phase 10 — Telemetry Stub and Team Hardening
**Intent**: Add the telemetry endpoint stub and harden the API for teammate integration and eventual cloud deployment.

**Expected Outcomes**:
- `POST /api/v1/telemetry` accepts spacecraft vitals and maps them to a query
- All teammates can run the backend with one command after cloning
- `backend/README.md` is complete
- Architecture is IBM Cloud Code Engine-ready (env-var driven, no hardcoded `localhost`)

**Todo List**:
1. Add `TelemetryRequest` Pydantic model to `schemas.py`
2. Add `POST /api/v1/telemetry` route: convert vitals to natural language context string (e.g., `"Current readings: O2=96%, CO2=0.42%, Temp=21.4°C in Module 2"`) and pass as `message` to `pipeline.run_query()`
3. Verify all config values come from `.env` — no hardcoded `localhost`, ports, or paths
4. Write `backend/README.md`: prerequisites, `pip install -r requirements.txt`, `.env` setup guide, `uvicorn` run command, test command, mock mode instructions, IBM Cloud Code Engine deployment notes
5. Create `examples/` folder with `curl` examples for each endpoint
6. Add a note in README: **before deploying to any hosted environment, add `API_KEY` auth to all routes**

**Status**: `[ ] pending`

---

## Testing Strategy

### Layer-by-layer independence

| Layer | Test type | What is tested | Dependencies mocked |
|---|---|---|---|
| `pdf_extractor` | Unit | Text + page number extraction | Real small PDF fixture in `tests/fixtures/` |
| `chunker` | Unit | Chunk size, overlap, boundary conditions | None |
| `embedder` | Unit | Interface contract, dimension consistency | Local `all-MiniLM-L6-v2` only — no IBM credentials needed |
| `chroma_store` | Integration | Upsert + query round-trip | Local ChromaDB in a temp directory |
| `retriever` | Integration | Semantic recall for known queries | Pre-loaded local ChromaDB fixture |
| `prompt_builder` | Unit | Prompt structure, history injection, no context leak | None |
| `granite_client` | Unit | Correct API call construction | Mock watsonx response fixture |
| `conversation` | Unit | Write + read history, turn ordering, max-turns limit | In-memory SQLite |
| `pipeline` | Integration | Full flow with mock Granite | Mock Granite, real ChromaDB fixture |
| `api` | E2E | HTTP request/response contract | Mock pipeline in MOCK_MODE |
| `feedback_store` | Unit | Write + read feedback records | In-memory SQLite |

### Retrieval QA (shared team responsibility)
`tests/retrieval_qa.py` — loads the real vector store, runs a set of known queries, prints top-3 results per query. Every teammate runs this before the demo to verify retrieval quality has not regressed. Each person is responsible for at least 3 test queries.

### Hallucination spot-check
After any change to `prompt_builder.py`, run 5 standard queries and manually verify every procedure step is traceable to a source chunk. Record results in `tests/evaluation_results.md`.

---

## Environment Variables

All required variables for `.env.example`:

```bash
# ─── IBM watsonx.ai ────────────────────────────────────────────────────────────
# Get these from: https://cloud.ibm.com → watsonx.ai project → Manage → General
WATSONX_API_KEY=
WATSONX_PROJECT_ID=
WATSONX_URL=https://us-south.ml.cloud.ibm.com

# ─── Model configuration ───────────────────────────────────────────────────────
# Confirmed available on WML Lite instance (us-south) as of 2026-08
GRANITE_MODEL_ID=ibm/granite-4-h-small
EMBEDDING_MODEL_ID=ibm/slate-30m-english-rtrvr-v2
RERANKER_MODEL_ID=cross-encoder/ms-marco-minilm-l-12-v2
# NOTE: granite_client.py (Phase 5) must use /ml/v1/text/chat — /ml/v1/text/generation is deprecated

# ─── Vector store ──────────────────────────────────────────────────────────────
CHROMA_DB_PATH=./data/chroma_db

# ─── Development ───────────────────────────────────────────────────────────────
# Set MOCK_MODE=true to run without IBM credentials (uses local embedder + fixture responses)
MOCK_MODE=true
LOG_LEVEL=INFO

# ─── API ───────────────────────────────────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
# Add your frontend dev server URL here
CORS_ORIGINS=http://localhost:3000,http://localhost:5173

# ─── Conversation history ──────────────────────────────────────────────────────
CONVERSATION_MAX_TURNS=3
CONVERSATION_DB_PATH=./data/conversation.db

# ─── Feedback ──────────────────────────────────────────────────────────────────
FEEDBACK_DB_PATH=./data/feedback.db
```

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| IBM watsonx.ai credentials not available during development | High | High | `MOCK_MODE=true` default — all phases except Phase 5 are completable without credentials; Phase 0 walks through setup |
| Granite returns malformed JSON | Medium | High | Response validator wraps JSON parsing in `try/except`; falls back to a safe `confidence: "insufficient"` response |
| NASA PDF URLs have changed or been reorganized | Medium | Medium | `scripts/download_nasa_docs.py` logs failures; fall back to manual search at ntrs.nasa.gov |
| NASA PDFs have complex layouts (columns, tables, figures) | High | Medium | `pdfplumber` handles most cases; log extraction warnings per page rather than crashing |
| Chunk boundaries break mid-procedure | Medium | High | 64-token overlap ensures procedure steps are rarely split; all teammates run retrieval QA |
| Retrieval misses relevant docs due to vocabulary mismatch | Medium | High | Semantic embeddings handle paraphrase; QA with astronaut-scenario queries before demo |
| ChromaDB data loss if `chroma_db/` is deleted | Medium | Medium | Re-ingest with `scripts/ingest.py`; takes ~minutes for the current document set |
| IBM Granite rate limits during demo | Low | High | Pre-cache responses for common demo queries; `MOCK_MODE=true` as instant fallback |
| Frontend CORS issues | Medium | Low | CORS middleware configured via `CORS_ORIGINS` env var |
| ASTRIDResponse schema rejected by frontend teammate | Medium | High | Get schema approval during Phase 1 before any other teammate builds against it |
| Team member cannot run backend locally | Medium | Medium | `MOCK_MODE=true` default + clear README = zero-credential local start |

---

## Remaining Open Questions

> All original questions have been answered except the following, which require teammate input:

1. **Frontend schema approval (blocker for Phase 1 completion)**: Share `backend/api/schemas.py` with the frontend teammate and get explicit sign-off on `ASTRIDResponse` field names and structure before Phase 2 begins.

2. **Voice teammate query format (confirm before Phase 8)**: The `POST /api/v1/query` endpoint with `{ "message": "...", "conversation_id": "..." }` is designed to be compatible with transcribed voice input. Confirm with the voice teammate that this matches what their component will send.

3. **IBM Cloud Code Engine deployment (decide before Phase 10)**: If the demo will be hosted rather than run locally, the team needs to provision a Code Engine instance. The architecture is already designed to support this (env-var driven), but someone needs to own the deployment step.

---

## First Implementation Task

After plan approval, the correct sequence is:

1. **Phase 0** (you, now): Create IBM Cloud account → provision watsonx.ai → get `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` → verify with the `curl` test → store in `.env`
2. **Phase 1** (switch to Agent mode): Build the project skeleton with mock pipeline → share schema with frontend teammate for approval

Phase 1 is the right coding starting point because:
- It unblocks all three teammates immediately (they can call `/api/v1/query` and get a real response)
- It requires zero IBM credentials (mock mode works out of the box)
- It establishes the Pydantic schemas that become the team's shared contract
- It is small, testable, and completable in a single session
