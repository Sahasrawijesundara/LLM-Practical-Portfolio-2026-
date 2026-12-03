import sys
import os
import json
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from hybrid_rag import HybridRerankRetriever

DATASET_PATH = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
PERSIST_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))

def evaluate_mode(retriever_engine, llm, dataset, mode="baseline"):
    hits_at_5 = 0
    reciprocal_ranks = []
    answer_hits = 0
    latencies = []

    prompt = ChatPromptTemplate.from_template(
        "Answer strictly from the context:\n\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    chain = prompt | llm | StrOutputParser()

    for item in dataset:
        query = item["question"]
        keyword = item["expected_keyword"].lower()

        t0 = time.time()
        if mode == "hybrid":
            docs = retriever_engine.retrieve_hybrid_reranked(query, top_n=5)
        else:
            docs = retriever_engine.retrieve_baseline(query, top_n=5)

        context = "\n\n".join(d.page_content for d in docs)
        answer = chain.invoke({"context": context, "question": query})
        latencies.append(time.time() - t0)

        found_rank = 0
        for rank, d in enumerate(docs, start=1):
            if keyword in d.page_content.lower():
                found_rank = rank
                break

        if found_rank > 0:
            hits_at_5 += 1
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

        if keyword in answer.lower():
            answer_hits += 1

    n = len(dataset)
    return {
        "Recall@5": round(hits_at_5 / n, 3),
        "MRR": round(sum(reciprocal_ranks) / n, 3),
        "Answer Correctness": f"{round((answer_hits / n) * 100, 1)}%",
        "Avg Latency (s)": round(sum(latencies) / n, 2)
    }

def main():
    with open(DATASET_PATH, "r", encoding="utf-8-sig") as f:
        dataset = json.load(f)

    retriever_engine = HybridRerankRetriever(persist_directory=PERSIST_DIR)
    llm = ChatOllama(model="llama3.2:3b", temperature=0.1)

    print("Running Baseline Dense Vector Evaluation...")
    baseline_metrics = evaluate_mode(retriever_engine, llm, dataset, mode="baseline")

    print("Running Group 1 Hybrid + Rerank Evaluation...")
    hybrid_metrics = evaluate_mode(retriever_engine, llm, dataset, mode="hybrid")

    print("\n=== EXPERIMENTAL COMPARISON RESULTS ===")
    print(f"{'Metric':<22} | {'Baseline RAG':<15} | {'Hybrid + Rerank (Group 1)'}")
    print("-" * 68)
    for key in baseline_metrics:
        print(f"{key:<22} | {str(baseline_metrics[key]):<15} | {str(hybrid_metrics[key])}")

if __name__ == "__main__":
    main()
