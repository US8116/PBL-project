# AI-Powered PDF Question Answering System (RAG)

An interactive Generative AI web application that lets users upload PDF documents and ask natural-language questions, returning grounded answers with exact source citations, cosine similarity analytics, and exportable Q&A logs.

## Features
- **Multi-PDF Ingestion:** Upload one or more PDF files and extract text page by page with source and page metadata (`pypdf`).
- **Smart Overlapping Chunking:** Configurable word-based chunk size and overlap to preserve context across boundaries.
- **TF-IDF + Cosine Similarity Retrieval:** Fast vector indexing and Top-K chunk retrieval using `scikit-learn`.
- **Dual Answer Engine:**
  - **Gemini GenAI Mode:** Uses Google's `gemini-2.5-flash` (via `google-genai`) with strict grounded prompting to prevent hallucinations.
  - **Offline Extractive Mode:** Works immediately even without an API key by surfacing the highest-scoring passages.
- **Retrieval Analytics & Dataset Export:** Interactive `Plotly` charts for similarity scores and chunk distributions, a built-in 20-question `qa_dataset.csv` benchmark, and one-click CSV/JSON log export (`pandas`).

## Project Structure
```
ai-pdf-qa-system/
├── app.py                  # Complete Streamlit + RAG application
├── qa_dataset.csv          # Benchmark Q&A dataset (20 records)
├── requirements.txt        # Python dependencies
├── Project_Report.pdf      # Project overview + UI & output screenshots
└── README.md               # Setup and usage guide
```

## Quick Start (Run Locally)
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
3. **Optional — Enable Full Gemini GenAI Mode:**
   - Get a free API key from [Google AI Studio](https://aistudio.google.com/).
   - Paste it into the sidebar password box (or set the `GEMINI_API_KEY` environment variable).
   - Never hardcode or commit your API key to GitHub.

## Tech Stack
- **Language:** Python
- **Web UI:** Streamlit
- **PDF Parsing:** pypdf
- **Retrieval & ML:** Scikit-learn (TF-IDF, Cosine Similarity), NumPy
- **Generative AI:** Google Gemini API (`google-genai`)
- **Data & Visualization:** Pandas, Plotly
