# PUSL 3205 - Group 1: Hybrid Retrieval & Cross-Encoder Reranking RAG Assistant

## Project Overview
An enhanced RAG University Knowledge Assistant built with Python, LangChain, ChromaDB, Ollama, and Streamlit. Combines BM25 lexical search, ChromaDB dense vector search, Reciprocal Rank Fusion (RRF), and a Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2).

## Directory Structure
- app.py: Streamlit web UI with dynamic multi-PDF upload and Baseline vs. Hybrid+Rerank toggle
- hybrid_rag.py: Core Group 1 retrieval engine (Dense + BM25 + RRF + Cross-Encoder)
- ingest.py: CLI PDF ingestion and ChromaDB indexing script
- rag_pipeline.py: CLI baseline RAG query script
- eval/eval_dataset.json: 15 ground-truth Q&A pairs from the NSBM Computing Awards Handbook
- eval/evaluate.py: Automated benchmark script measuring Recall@5, MRR, Answer Correctness, and Latency
- requirements.txt: Pinned Python dependencies

## Setup & Execution Instructions
1. Activate virtual environment & install dependencies:
   python -m venv rag_env
   .\rag_env\Scripts\Activate.ps1
   pip install -r requirements.txt
2. Pull local models in Ollama:
   ollama pull llama3.2:3b
   ollama pull qwen3-embedding:0.6b
3. Place PDFs in ./data and index them:
   python ingest.py
4. Launch the Streamlit app:
   streamlit run app.py
5. Run the evaluation benchmark:
   python .\eval\evaluate.py
