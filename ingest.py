import os
import glob
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "./data"
PERSIST_DIR = "./chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"

def ingest_documents():
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR}. Add university PDFs and retry.")
        return

    all_docs = []
    for pdf_path in pdf_files:
        print(f"Loading: {os.path.basename(pdf_path)}")
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_file"] = os.path.basename(pdf_path)
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)
    print(f"Total chunks created: {len(chunks)}")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    print(f"Vector store saved successfully to {PERSIST_DIR}")

if __name__ == "__main__":
    ingest_documents()
