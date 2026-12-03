import os
import time
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from hybrid_rag import HybridRerankRetriever

st.set_page_config(page_title="University AI Assistant", page_icon="🎓", layout="wide")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on uploaded university documents (Baseline vs. Hybrid + Reranking)")

PERSIST_DIR = "./chroma_db"
DATA_DIR = "./data"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

embeddings = OllamaEmbeddings(model=EMBED_MODEL)
llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

with st.sidebar:
    st.header("⚙️ Retrieval Architecture")
    retrieval_mode = st.radio(
        "Select Pipeline:",
        ["Hybrid + Cross-Encoder Rerank (Group 1)", "Baseline Dense Vector Search"]
    )
    top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=8, value=4)

    st.divider()
    st.header("📄 Multi-PDF Upload")
    uploaded_files = st.file_uploader(
        "Upload university PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )
    if st.button("Process & Index PDFs") and uploaded_files:
        with st.spinner("Chunking and indexing PDFs into ChromaDB..."):
            os.makedirs(DATA_DIR, exist_ok=True)
            all_docs = []
            for uploaded_file in uploaded_files:
                save_path = os.path.join(DATA_DIR, uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                loader = PyMuPDFLoader(save_path)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source_file"] = uploaded_file.name
                all_docs.extend(docs)

            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
            chunks = splitter.split_documents(all_docs)

            Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=PERSIST_DIR
            )
            st.cache_resource.clear()
            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s)!")

@st.cache_resource
def load_retriever():
    return HybridRerankRetriever(persist_directory=PERSIST_DIR, embed_model=EMBED_MODEL)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Ask your university question..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
        answer = "Please upload and process at least one PDF document from the sidebar first."
        with st.chat_message("assistant"):
            st.warning(answer)
    else:
        start_time = time.time()
        retriever_engine = load_retriever()

        if "Hybrid" in retrieval_mode:
            docs = retriever_engine.retrieve_hybrid_reranked(query, top_n=top_k)
        else:
            docs = retriever_engine.retrieve_baseline(query, top_n=top_k)

        context = "\n\n".join(
            f"[{d.metadata.get('source_file', 'Doc')} - Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
            for d in docs
        )

        prompt = ChatPromptTemplate.from_template(
            """Answer the question based ONLY on the provided university handbook context.
Cite the source file and page number when available. If the answer is not in the context, state that clearly.

Context:
{context}

Question: {question}
Answer:"""
        )

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating answer..."):
                chain = prompt | llm | StrOutputParser()
                response = chain.invoke({"context": context, "question": query})
                latency = time.time() - start_time

                st.markdown(response)
                st.caption(f"⏱️ Latency: {latency:.2f}s | Mode: {retrieval_mode}")

                with st.expander("🔍 View Retrieved & Reranked Chunks"):
                    for i, d in enumerate(docs, 1):
                        st.markdown(
                            f"**Rank {i}** — `{d.metadata.get('source_file', 'Unknown')}` (Page {d.metadata.get('page', 0) + 1})"
                        )
                        st.text(d.page_content[:400] + "...")

        answer = response

    st.session_state.messages.append({"role": "assistant", "content": answer})
