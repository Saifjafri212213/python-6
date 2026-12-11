# RAG Assignment — Image-to-Text Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) assistant built over an **image-only scanned PDF** (`data/meridian_ops_handbook_scanned.pdf`, 8 pages, 0 embedded text characters). Implements indexing, hybrid retrieval, grounded generation, and evaluation across Steps 0–8.

---

## Pipeline Architecture (Steps 0–8)

### Indexing (Build Once)
1. **Load & Extract (`src/step1_ocr.py`)**: Renders each scanned PDF page to PNG at 200 DPI (`pymupdf`) and extracts text via **Tesseract OCR** (`pytesseract`), verifying `0` embedded PDF characters and retaining `page_number` metadata.
2. **Clean (`src/step2_clean.py`)**: Applies five cleaning operations while preserving `page_number` metadata:
   - **Text Normalization**: Unicode NFKC, smart quotes, em/en-dashes, soft-hyphen repair.
   - **Header & Footer Removal**: Detects and strips recurring top/bottom document banners across pages.
   - **Page Number Removal**: Strips body page-number labels (`Page X of Y`) from text while keeping `page_number` in metadata.
   - **Whitespace Cleaning**: Collapses extra spaces and rejoins OCR-wrapped lines within paragraphs.
   - **Duplicate Text Removal**: Removes repeated compliance notices and duplicated boilerplate lines.
3. **Chunk (`src/step3_chunk.py`)**: **Semantic Chunking** using Sentence Transformer (`all-MiniLM-L6-v2`) sentence embeddings and cosine-similarity breakpoints with heading awareness (`min_chars=280`, `max_chars=900`).
4. **Embed (`src/step4_embed.py`)**: Encodes all semantic chunks into L2-normalized 384-dimensional dense vectors using **`all-MiniLM-L6-v2`**.
5. **Vector Store (`src/step5_store.py`)**: Persists chunks, embeddings, and `page_number` metadata in **ChromaDB** (`cosine` distance).

### Query Time (Every Question)
6. **Retrieve (`src/step6_retrieve.py`)**: **Hybrid Search RAG** combining **BM25** keyword search (`rank-bm25`) and **dense vector search** (`ChromaDB`), merged with **Reciprocal Rank Fusion (RRF, $k=60$)** to return **Top $K = 3$** chunks.
7. **Generate Answer (`src/step7_generate.py`)**: Supports Anthropic (`claude-haiku-5.5` via Anthropic SDK), Ollama (`OLLAMA_MODEL`), and a zero-config **Local Grounded Extractive** fallback (`--provider auto|anthropic|ollama|local`) with strict context-only grounding, `[Page X]` citations, and explicit refusal when the answer is not in the retrieved document.

### Evaluation
8. **Evaluate (`src/step8_evaluate.py`)**: Compares **Pipeline A (Naive RAG baseline: plain top-3 dense search)** against **Pipeline B (Required pipeline: Steps 1–7)** across `golden_test_set.csv` (12 answerable real-problem questions + 3 out-of-scope refusal questions) and writes `results.csv`.

---

## Project Structure

```text
.
├── main.py                               # End-to-end CLI runner (Steps 0–8 + Demo mode)
├── golden_test_set.csv                   # 15 evaluation questions (12 answerable + 3 to refuse)
├── requirements.txt                      # Python dependencies
├── .env.example                          # Environment variables template
├── data/
│   └── meridian_ops_handbook_scanned.pdf # Generated 8-page image-only scanned PDF
└── src/
    ├── __init__.py
    ├── config.py                         # Paths, model names, chunking & retrieval parameters
    ├── pdf_generator.py                  # Generates the image-only scanned PDF
    ├── step1_ocr.py                      # Step 1: PDF -> PNG -> Tesseract OCR
    ├── step2_clean.py                    # Step 2: 5-stage OCR text cleaning
    ├── step3_chunk.py                    # Step 3: Semantic chunking
    ├── step4_embed.py                    # Step 4: SBERT embeddings
    ├── step5_store.py                    # Step 5: ChromaDB persistence
    ├── step6_retrieve.py                 # Step 6: Dense baseline + Hybrid BM25/Dense/RRF
    ├── step7_generate.py                 # Step 7: Context-only cited/refusal LLM generation
    └── step8_evaluate.py                 # Step 8: Golden test set evaluation & metrics
```

---

## Prerequisites & Setup

- **Python**: 3.13+
- **System OCR**: Tesseract (`brew install tesseract` on macOS)
- **LLM Environment Variables** (in `.env` or shell): `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`), `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`

Create and populate the virtual environment:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

---

## How to Run

### 1. Generate the Scanned Image-Only PDF
```bash
.venv/bin/python -m src.pdf_generator
```

### 2. Run Indexing & Retrieval Only (Steps 0–6, no LLM API key required)
```bash
.venv/bin/python main.py --skip-llm
```

### 3. Full Pipeline Run (Steps 0–8, writes `results.csv` and `terminal_output.txt`)
Uses Anthropic automatically when `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is set, or falls back to local grounded extractive mode:
```bash
.venv/bin/python main.py --save-terminal-log
```
Force a specific backend (`auto`, `anthropic`, `ollama`, or `local`):
```bash
.venv/bin/python main.py --provider local --save-terminal-log
```
Specify a custom student/team label:
```bash
.venv/bin/python main.py --student "Your Name (Roll No)" --save-terminal-log
```

### 4. Live Demo Mode (3 demo questions + 1 live instructor question)
```bash
.venv/bin/python main.py --demo --skip-eval
```
Or supply the instructor's question via CLI:
```bash
.venv/bin/python main.py --instructor-question "How quickly must we report a leaked mcs_live_ API key?" --skip-eval
```
