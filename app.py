"""
AI-Powered PDF Question Answering System (RAG)
Winter Internship Final Project - Topic 8 (Generative AI)

Architecture:
1. PDF Ingestion (pypdf) -> Extracts text page-by-page with source & page metadata.
2. Text Chunking -> Splits text into overlapping word chunks to preserve context.
3. Vector Indexing (Scikit-learn TF-IDF + Cosine Similarity) -> Ranks top-K relevant chunks.
4. Answer Generation (Google Gemini API via google-genai, with Extractive Offline Fallback).
5. Analytics & Logging (Pandas + Plotly) -> Visualizes chunk similarity & exports Q&A logs.
"""

import os
import re
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. Text Processing & PDF Ingestion
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize whitespace and strip stray control characters from extracted PDF text."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_pdfs(uploaded_files) -> List[Dict]:
    """Extract text page by page from one or more uploaded Streamlit PDF files."""
    pages_data = []
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                pages_data.append({
                    "source": uploaded_file.name,
                    "page": page_num,
                    "text": cleaned,
                })
    return pages_data


def chunk_documents(
    pages_data: List[Dict],
    chunk_size: int = 200,
    overlap: int = 40,
) -> List[Dict]:
    """Split extracted pages into overlapping word chunks with metadata."""
    chunks = []
    chunk_id = 1
    step = max(1, chunk_size - overlap)

    for page_item in pages_data:
        words = page_item["text"].split()
        if not words:
            continue

        if len(words) <= chunk_size:
            chunks.append({
                "chunk_id": chunk_id,
                "source": page_item["source"],
                "page": page_item["page"],
                "word_count": len(words),
                "text": " ".join(words),
            })
            chunk_id += 1
        else:
            for start in range(0, len(words), step):
                end = start + chunk_size
                chunk_words = words[start:end]
                if not chunk_words:
                    break
                chunks.append({
                    "chunk_id": chunk_id,
                    "source": page_item["source"],
                    "page": page_item["page"],
                    "word_count": len(chunk_words),
                    "text": " ".join(chunk_words),
                })
                chunk_id += 1
                if end >= len(words):
                    break
    return chunks


# ---------------------------------------------------------------------------
# 2. Vector Indexing & Retrieval (TF-IDF + Cosine Similarity)
# ---------------------------------------------------------------------------

def build_retriever(chunks: List[Dict]) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Build a TF-IDF vector index over all text chunks."""
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix


def retrieve_relevant_chunks(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    chunks: List[Dict],
    top_k: int = 3,
) -> List[Dict]:
    """Retrieve the top-K most relevant chunks for a user query using cosine similarity."""
    query_vec = vectorizer.transform([clean_text(query)])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    k = min(top_k, len(chunks))
    top_indices = np.argsort(similarities)[::-1][:k]

    results = []
    for idx in top_indices:
        chunk_copy = dict(chunks[idx])
        chunk_copy["similarity"] = float(similarities[idx])
        results.append(chunk_copy)
    return results


# ---------------------------------------------------------------------------
# 3. Answer Generation (Gemini API + Extractive Fallback)
# ---------------------------------------------------------------------------

def generate_answer_with_gemini(
    query: str,
    retrieved_chunks: List[Dict],
    api_key: str,
    model_name: str = "gemini-2.5-flash",
    temperature: float = 0.2,
) -> Tuple[str, str]:
    """Generate a grounded RAG response using the Google Gemini API."""
    if not GENAI_AVAILABLE:
        return (
            "The `google-genai` package is not installed. Run `pip install google-genai` "
            "or continue in Extractive Fallback Mode.",
            "error",
        )

    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Chunk {i} | Source: {chunk['source']}, Page {chunk['page']} | "
            f"Relevance: {chunk['similarity']:.2f}]\n{chunk['text']}"
        )
    context_str = "\n\n".join(context_blocks)

    prompt = f"""You are an accurate, helpful AI PDF Question Answering assistant.
Answer the user's question using ONLY the provided document context below.
Rules:
1. Base your answer strictly on the context. Do not invent facts outside the context.
2. Cite the source file and page number in brackets, e.g., [Source: file.pdf, Page 2].
3. If the provided context does not contain enough information to answer the question, respond clearly: "I could not find the answer to this question in the uploaded document(s)."
4. Keep the answer clear, well-structured, and concise.

--- DOCUMENT CONTEXT ---
{context_str}
--- END CONTEXT ---

User Question: {query}
Answer:"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            return "The model returned an empty response. Please try rephrasing your question.", "warning"
        return answer_text, "gemini"
    except Exception as exc:
        return f"Gemini API Error: {exc}\n\nFalling back to retrieved excerpts below.", "error"


def generate_extractive_answer(query: str, retrieved_chunks: List[Dict]) -> str:
    """Offline extractive fallback when no Gemini API key is configured."""
    if not retrieved_chunks or retrieved_chunks[0]["similarity"] < 0.03:
        return (
            "I could not find a relevant passage matching your question in the loaded document(s). "
            "Try rephrasing your question with terms from the document."
        )

    best = retrieved_chunks[0]
    response_lines = [
        f"**Most Relevant Answer Excerpt** *(Source: {best['source']}, Page {best['page']} | "
        f"Match Score: {best['similarity']*100:.1f}%)*:",
        f"> {best['text']}",
    ]
    if len(retrieved_chunks) > 1 and retrieved_chunks[1]["similarity"] >= 0.05:
        second = retrieved_chunks[1]
        response_lines.append(
            f"\n**Additional Supporting Context** *(Source: {second['source']}, Page {second['page']} | "
            f"Match Score: {second['similarity']*100:.1f}%)*:"
        )
        response_lines.append(f"> {second['text']}")

    response_lines.append(
        "\n*Tip: Enter a free Google Gemini API key in the sidebar to enable full Generative AI synthesis.*"
    )
    return "\n".join(response_lines)


# ---------------------------------------------------------------------------
# 4. Dataset Helper
# ---------------------------------------------------------------------------

def load_benchmark_dataset(csv_path: str = "qa_dataset.csv") -> Optional[pd.DataFrame]:
    """Load the project benchmark dataset CSV if present in the working directory."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


def load_sample_knowledge_from_dataset(df: pd.DataFrame) -> List[Dict]:
    """Convert context passages from qa_dataset.csv into document pages for instant demo."""
    pages_data = []
    for idx, row in df.iterrows():
        pages_data.append({
            "source": str(row.get("source_document", "Sample_Knowledge_Base.pdf")),
            "page": int(row.get("id", idx + 1)),
            "text": clean_text(str(row.get("context_passage", ""))),
        })
    return pages_data


# ---------------------------------------------------------------------------
# 5. Streamlit Application UI
# ---------------------------------------------------------------------------

def init_session_state():
    defaults = {
        "chunks": [],
        "vectorizer": None,
        "tfidf_matrix": None,
        "doc_names": [],
        "total_pages": 0,
        "chat_history": [],
        "qa_logs": [],
        "last_retrieved": [],
        "last_query": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main():
    st.set_page_config(
        page_title="AI-Powered PDF Question Answering System",
        page_icon="📄",
        layout="wide",
    )
    init_session_state()

    # Header
    st.title("📄 AI-Powered PDF Question Answering System")
    st.caption(
        "Retrieval-Augmented Generation (RAG) • Built with Python, Streamlit, Scikit-learn, Pandas, Plotly & Gemini API"
    )

    benchmark_df = load_benchmark_dataset("qa_dataset.csv")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ Configuration")

        default_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Google Gemini API Key (Optional for Demo)",
            value=default_key,
            type="password",
            help="Get a free API key at aistudio.google.com. Leave blank to use Offline Extractive Mode.",
        )

        model_name = st.selectbox(
            "Gemini Model",
            options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
            index=0,
        )

        temperature = st.slider("LLM Temperature", 0.0, 1.0, 0.2, 0.1)

        st.divider()
        st.subheader("📑 Document Processing")
        chunk_size = st.slider("Chunk Size (words)", 80, 400, 200, 20)
        overlap = st.slider("Chunk Overlap (words)", 10, 100, 40, 10)
        top_k = st.slider("Top-K Retrieved Chunks", 1, 8, 3, 1)

        uploaded_files = st.file_uploader(
            "Upload PDF Document(s)",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("🚀 Process Uploaded PDFs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            else:
                with st.spinner("Extracting text and building TF-IDF search index..."):
                    pages_data = extract_text_from_pdfs(uploaded_files)
                    if not pages_data:
                        st.error(
                            "No selectable text could be extracted. The PDF may be scanned images."
                        )
                    else:
                        chunks = chunk_documents(pages_data, chunk_size=chunk_size, overlap=overlap)
                        vectorizer, tfidf_matrix = build_retriever(chunks)
                        st.session_state.chunks = chunks
                        st.session_state.vectorizer = vectorizer
                        st.session_state.tfidf_matrix = tfidf_matrix
                        st.session_state.doc_names = [f.name for f in uploaded_files]
                        st.session_state.total_pages = len(pages_data)
                        st.session_state.chat_history = []
                        st.session_state.last_retrieved = []
                        st.success(
                            f"Indexed {len(uploaded_files)} PDF(s), {len(pages_data)} pages into {len(chunks)} chunks!"
                        )

        if benchmark_df is not None:
            st.markdown("---")
            if st.button("📚 Load Built-in Sample Knowledge Base", use_container_width=True):
                pages_data = load_sample_knowledge_from_dataset(benchmark_df)
                chunks = chunk_documents(pages_data, chunk_size=chunk_size, overlap=overlap)
                vectorizer, tfidf_matrix = build_retriever(chunks)
                st.session_state.chunks = chunks
                st.session_state.vectorizer = vectorizer
                st.session_state.tfidf_matrix = tfidf_matrix
                st.session_state.doc_names = sorted(benchmark_df["source_document"].unique().tolist())
                st.session_state.total_pages = len(pages_data)
                st.session_state.chat_history = []
                st.session_state.last_retrieved = []
                st.success(f"Loaded built-in sample dataset ({len(chunks)} indexed passages)!")

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    # ---------------- Top Metrics ----------------
    active_mode = "Gemini GenAI (RAG)" if api_key.strip() else "Offline Extractive Mode"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents Loaded", len(st.session_state.doc_names))
    m2.metric("Pages / Passages", st.session_state.total_pages)
    m3.metric("Indexed Chunks", len(st.session_state.chunks))
    m4.metric("Active Engine", active_mode)

    # ---------------- Main Tabs ----------------
    tab_chat, tab_analytics, tab_dataset = st.tabs([
        "💬 Ask PDF (Q&A)",
        "📊 Retrieval Analytics",
        "🗂️ Dataset & Export Logs",
    ])

    # === TAB 1: Q&A CHAT ===
    with tab_chat:
        if not st.session_state.chunks:
            st.info(
                "👈 Upload one or more PDF files in the sidebar and click **Process Uploaded PDFs**, "
                "or click **Load Built-in Sample Knowledge Base** to test immediately."
            )
        else:
            st.caption(f"Loaded sources: {', '.join(st.session_state.doc_names)}")

            # Render existing chat messages
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        with st.expander("🔍 View Retrieved Source Chunks"):
                            for idx, src in enumerate(msg["sources"], start=1):
                                st.markdown(
                                    f"**{idx}. {src['source']} — Page {src['page']}** "
                                    f"*(Cosine Similarity: `{src['similarity']*100:.1f}%`)*"
                                )
                                st.write(src["text"])
                                if idx < len(msg["sources"]):
                                    st.divider()

            user_query = st.chat_input("Ask a question about your PDF document(s)...")

            if user_query:
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                with st.chat_message("user"):
                    st.markdown(user_query)

                with st.chat_message("assistant"):
                    with st.spinner("Searching document chunks and generating answer..."):
                        retrieved = retrieve_relevant_chunks(
                            query=user_query,
                            vectorizer=st.session_state.vectorizer,
                            tfidf_matrix=st.session_state.tfidf_matrix,
                            chunks=st.session_state.chunks,
                            top_k=top_k,
                        )
                        st.session_state.last_retrieved = retrieved
                        st.session_state.last_query = user_query

                        if api_key.strip():
                            answer, status = generate_answer_with_gemini(
                                query=user_query,
                                retrieved_chunks=retrieved,
                                api_key=api_key.strip(),
                                model_name=model_name,
                                temperature=temperature,
                            )
                            if status == "error":
                                fallback = generate_extractive_answer(user_query, retrieved)
                                answer = f"{answer}\n\n{fallback}"
                            engine_used = f"Gemini ({model_name})" if status == "gemini" else "Extractive Fallback"
                        else:
                            answer = generate_extractive_answer(user_query, retrieved)
                            engine_used = "Offline Extractive"

                        st.markdown(answer)
                        with st.expander("🔍 View Retrieved Source Chunks"):
                            for idx, src in enumerate(retrieved, start=1):
                                st.markdown(
                                    f"**{idx}. {src['source']} — Page {src['page']}** "
                                    f"*(Cosine Similarity: `{src['similarity']*100:.1f}%`)*"
                                )
                                st.write(src["text"])
                                if idx < len(retrieved):
                                    st.divider()

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved,
                })

                top_score = retrieved[0]["similarity"] if retrieved else 0.0
                top_source = (
                    f"{retrieved[0]['source']} (Page {retrieved[0]['page']})"
                    if retrieved
                    else "N/A"
                )
                st.session_state.qa_logs.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "question": user_query,
                    "answer": answer,
                    "top_source": top_source,
                    "top_similarity": round(top_score, 4),
                    "engine": engine_used,
                })

    # === TAB 2: RETRIEVAL ANALYTICS ===
    with tab_analytics:
        if not st.session_state.chunks:
            st.info("Process a PDF or load the sample knowledge base to view document & retrieval analytics.")
        else:
            col_a, col_b = st.columns(2)

            with col_a:
                st.subheader("Top-K Chunk Similarity Scores")
                if st.session_state.last_retrieved:
                    st.caption(f"Latest Query: *{st.session_state.last_query}*")
                    ret_df = pd.DataFrame([
                        {
                            "Chunk": f"Chunk {c['chunk_id']} (P.{c['page']})",
                            "Source": c["source"],
                            "Similarity (%)": round(c["similarity"] * 100, 2),
                        }
                        for c in st.session_state.last_retrieved
                    ])
                    fig_sim = px.bar(
                        ret_df,
                        x="Chunk",
                        y="Similarity (%)",
                        color="Source",
                        text="Similarity (%)",
                        title="Relevance of Retrieved Chunks",
                    )
                    fig_sim.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_sim.update_layout(yaxis_range=[0, max(105, ret_df["Similarity (%)"].max() + 15)])
                    st.plotly_chart(fig_sim, use_container_width=True)
                else:
                    st.info("Ask a question in the Q&A tab to visualize chunk similarity scores.")

            with col_b:
                st.subheader("Indexed Chunk Length Distribution")
                chunks_df = pd.DataFrame(st.session_state.chunks)
                fig_len = px.histogram(
                    chunks_df,
                    x="word_count",
                    color="source",
                    nbins=15,
                    title="Words per Indexed Chunk",
                    labels={"word_count": "Word Count", "source": "Document"},
                )
                st.plotly_chart(fig_len, use_container_width=True)

            st.subheader("Indexed Document Chunks Explorer")
            st.dataframe(
                pd.DataFrame(st.session_state.chunks)[["chunk_id", "source", "page", "word_count", "text"]],
                use_container_width=True,
                hide_index=True,
            )

    # === TAB 3: DATASET & EXPORT LOGS ===
    with tab_dataset:
        st.subheader("1. Session Q&A Logs (Exportable)")
        if st.session_state.qa_logs:
            logs_df = pd.DataFrame(st.session_state.qa_logs)
            st.dataframe(logs_df, use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    label="⬇️ Download Q&A Logs as CSV",
                    data=logs_df.to_csv(index=False).encode("utf-8"),
                    file_name="session_qa_logs.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    label="⬇️ Download Q&A Logs as JSON",
                    data=json.dumps(st.session_state.qa_logs, indent=2).encode("utf-8"),
                    file_name="session_qa_logs.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.info("No questions asked yet in this session. Ask a question to populate exportable logs.")

        st.divider()
        st.subheader("2. Benchmark Dataset (`qa_dataset.csv`)")
        if benchmark_df is not None:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.dataframe(
                    benchmark_df[["id", "topic", "category", "difficulty", "question", "expected_answer"]],
                    use_container_width=True,
                    hide_index=True,
                )
            with c2:
                cat_counts = benchmark_df["category"].value_counts().reset_index()
                cat_counts.columns = ["Category", "Count"]
                fig_cat = px.pie(
                    cat_counts,
                    names="Category",
                    values="Count",
                    title="Dataset Category Distribution",
                    hole=0.4,
                )
                st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.warning("`qa_dataset.csv` not found in the current folder.")


if __name__ == "__main__":
    main()
