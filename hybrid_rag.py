from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

class HybridRerankRetriever:
    def __init__(self, persist_directory="./chroma_db", embed_model="qwen3-embedding:0.6b"):
        self.embeddings = OllamaEmbeddings(model=embed_model)
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )
        self.dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 10})
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.bm25_retriever = self._build_bm25_from_chroma()

    def _build_bm25_from_chroma(self):
        raw_data = self.vectorstore.get()
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw_data["documents"], raw_data["metadatas"])
        ]
        if not docs:
            return None
        bm25 = BM25Retriever.from_documents(docs)
        bm25.k = 10
        return bm25

    @staticmethod
    def reciprocal_rank_fusion(dense_docs, sparse_docs, rrf_k=60):
        scores = {}
        doc_map = {}

        for rank, doc in enumerate(dense_docs):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

        for rank, doc in enumerate(sparse_docs):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

        sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [doc_map[key] for key in sorted_keys]

    def retrieve_baseline(self, query, top_n=4):
        return self.vectorstore.similarity_search(query, k=top_n)

    def retrieve_hybrid_reranked(self, query, top_n=4):
        if self.bm25_retriever is None:
            return []

        dense_docs = self.dense_retriever.invoke(query)
        sparse_docs = self.bm25_retriever.invoke(query)
        fused_docs = self.reciprocal_rank_fusion(dense_docs, sparse_docs)[:10]

        if not fused_docs:
            return []

        pairs = [[query, doc.page_content] for doc in fused_docs]
        ce_scores = self.reranker.predict(pairs)
        reranked = sorted(zip(ce_scores, fused_docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in reranked[:top_n]]
