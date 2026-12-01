# 🔬 Research Paper Intelligence Assistant (Local Ollama Advanced RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-MiniLM--L6--v2-2563EB)

A **100% local, privacy-first Retrieval-Augmented Generation (RAG)** application built for rigorous scientific literature analysis, multi-paper comparative synthesis, and page-verified factual grounding—powered by **Ollama**, **ChromaDB**, **BM25**, **Cross-Encoder Reranking**, and **Streamlit**.

No external cloud LLM API keys are required: embeddings, cross-encoder reranking, vector search, and LLM generation all run locally on your machine.

---

## 🏗️ Multi-Stage RAG Architecture

```mermaid
flowchart LR
    A["📄 PDF Papers"] --> B["PyMuPDF Extractor<br/>(1-Indexed Pages + Text Cleaning)"]
    B --> C["Recursive Chunker<br/>(1000 chars / 200 overlap)"]
    C --> D["ChromaDB Dense<br/>(all-MiniLM-L6-v2, 384d)"]
    C --> E["BM25 Sparse<br/>(heapq Top-K)"]
    D --> F["Reciprocal Rank Fusion<br/>(RRF, k=60)"]
    E --> F
    F --> G["MS-MARCO Cross-Encoder<br/>(Precision Reranker + Balanced Comparison)"]
    G --> H["Contextual Compressor<br/>(Batched Sentence Scoring)"]
    H --> I["Local Ollama LLM<br/>(Real-Time Streaming + Page Citations)"]
```

---

## ✨ Key Features

- **100% Local & Private Execution**:
  - Uses your local **Ollama** server (`http://localhost:11434`) with dynamic model discovery and smart fallback (`resolve_model`) against installed models (e.g. `qwen2.5-coder:7b`, `qwen2.5-coder:1.5b`, `llama3.2:1b`).
  - Runs local Hugging Face neural weights (`all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`) with zero external API dependencies.
- **Page-Preserving PDF Ingestion & Normalization** (`src/pdf_reader.py`):
  - Built with `PyMuPDF` (`pymupdf`) to extract text per physical page while resolving ligatures (`fi`, `fl`), smart quotes, and hyphenated line breaks (`trans-\nformer` → `transformer`).
- **Semantic Chunking with Deterministic IDs** (`src/chunking.py`):
  - `RecursiveCharacterTextSplitter` (1,000-char chunks, 200-char overlap) preserving `paper_name`, `page`, and deterministic `chunk_id` metadata.
- **Cached Dense Embeddings & Incremental Vector Indexing** (`src/embeddings.py`, `src/vector_store.py`):
  - `all-MiniLM-L6-v2` (384 dimensions) with `lru_cache(maxsize=256)` on query embeddings.
  - Persistent **ChromaDB** (`hnsw:space: cosine`) skips re-embedding already indexed `chunk_id`s and supports atomic paper deletion.
- **Hybrid Search via Reciprocal Rank Fusion** (`src/bm25_retriever.py`, `src/hybrid_retriever.py`):
  - Combines ChromaDB cosine similarity with `BM25Okapi` (`heapq.nlargest` top-k selection) using RRF ($k=60$) across global, single-paper, and multi-paper scopes.
- **Precision Cross-Encoder Reranking & Balanced Comparison** (`src/reranker.py`, `src/pipeline.py`):
  - Scores `(query, passage)` pairs with `ms-marco-MiniLM-L-6-v2` and caches scores in memory.
  - Enforces balanced per-paper evidence allocation during multi-paper comparison so no selected paper is crowded out.
- **Batched Contextual Compression** (`src/compression.py`):
  - Merges short table rows/numeric metrics with their labels and scores all candidate sentences in a single batched Cross-Encoder forward pass before passing context to the LLM.
- **4-Tab Interactive Streamlit Dashboard** (`app.py`):
  1. **Research Q&A**: Real-time token streaming (`st.write_stream`), scope switching (`All indexed papers` / `Specific paper`), quick-inquiry chips, citation cards, latency telemetry, and evidence inspection.
  2. **Multi-Paper Comparison**: Automated Markdown comparison matrices across selected papers with one-click `.md` report download.
  3. **Pipeline X-Ray**: Live inspection of candidate counts, cross-encoder scores, token savings percentage, and before/after chunk compression.
  4. **Document Browser**: Cached per-page PDF text reader with case-insensitive keyword highlighting.

---

## 📁 Project Structure

```text
RAG Project/
├── app.py                      # Multi-tab Streamlit dashboard (Q&A, Compare, X-Ray, Viewer)
├── requirements.txt            # Python dependencies
├── download_model.py           # Direct downloader for local all-MiniLM-L6-v2 embedding model
├── download_reranker.py        # Direct downloader for local ms-marco-MiniLM-L-6-v2 reranker
├── .env.example                # Environment template (OLLAMA_MODEL, OLLAMA_HOST)
├── .gitignore                  # Excludes .env, venv/, models/, and data/chroma_db/
├── README.md                   # Project documentation
│
├── data/
│   ├── papers/                 # Research paper PDFs (includes sample.pdf)
│   └── chroma_db/              # Persistent ChromaDB storage (auto-created)
│
├── models/                     # Locally cached transformer weights (auto-created)
│   ├── all-MiniLM-L6-v2/
│   └── ms-marco-MiniLM-L-6-v2/
│
├── src/                        # Core modular RAG engine
│   ├── __init__.py
│   ├── pdf_reader.py           # Page-preserving PyMuPDF extractor + text cleaner
│   ├── chunking.py             # Page-aware RecursiveCharacterTextSplitter
│   ├── embeddings.py           # SentenceTransformer wrapper with LRU query cache
│   ├── vector_store.py         # Persistent ChromaDB manager & metadata filters
│   ├── bm25_retriever.py       # BM25 keyword retriever with heapq top-k & paper filter
│   ├── hybrid_retriever.py     # Reciprocal Rank Fusion (Dense + BM25)
│   ├── reranker.py             # Cross-Encoder precision reranker with pair cache
│   ├── compression.py          # Batched extractive sentence compressor
│   ├── generator.py            # Local Ollama streaming & citation prompt builder
│   └── pipeline.py             # End-to-end RAGPipeline orchestrator
│
└── test_*.py                   # Standalone stage-by-stage verification scripts
    ├── test_pdf.py             # Stage 1: PDF extraction
    ├── test_chunking.py        # Stage 2: Chunking & metadata
    ├── test_embeddings.py      # Stage 3: Dense embeddings
    ├── test_chroma.py          # Stage 4: ChromaDB storage & search
    ├── test_hybrid.py          # Stage 5: Hybrid RRF retrieval
    ├── test_reranker.py        # Stage 6: Cross-Encoder reranking
    ├── test_compression.py     # Stage 7: Contextual compression
    └── test_generator.py       # Stage 8: Full end-to-end RAG + Ollama generation
```

---

## 🚀 Quickstart Guide

### 1. Clone & Create a Virtual Environment

```powershell
git clone https://github.com/EswarGorantla/RAG_Ollama_Research_paper_analyser.git
cd RAG_Ollama_Research_paper_analyser

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download Local Embedding & Reranker Models

```powershell
.\venv\Scripts\python.exe download_model.py
.\venv\Scripts\python.exe download_reranker.py
```

### 3. Install & Start Local Ollama

Download Ollama from [ollama.com](https://ollama.com/), pull a model, and ensure the server is running:

```powershell
ollama pull qwen2.5-coder:7b
ollama serve
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` (optional—defaults work out of the box):

```powershell
Copy-Item .env.example .env
```

```env
OLLAMA_MODEL=qwen2.5-coder:7b
OLLAMA_HOST=http://localhost:11434
```

### 5. Launch the Streamlit Application

Always run Streamlit from the virtual environment so all dependencies resolve cleanly:

```powershell
.\venv\Scripts\streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🧪 Running Verification Tests

Test each pipeline stage independently or run the full end-to-end test:

```powershell
.\venv\Scripts\python.exe test_pdf.py          # Stage 1: PDF extraction
.\venv\Scripts\python.exe test_chunking.py     # Stage 2: Text chunking
.\venv\Scripts\python.exe test_embeddings.py   # Stage 3: Dense embeddings
.\venv\Scripts\python.exe test_chroma.py       # Stage 4: ChromaDB retrieval
.\venv\Scripts\python.exe test_hybrid.py       # Stage 5: Hybrid RRF search
.\venv\Scripts\python.exe test_reranker.py     # Stage 6: Cross-Encoder rerank
.\venv\Scripts\python.exe test_compression.py  # Stage 7: Contextual compression
.\venv\Scripts\python.exe test_generator.py    # Stage 8: End-to-end RAG + Ollama
```
