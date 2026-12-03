from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

PERSIST_DIR = "./chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

def main():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)
    prompt = ChatPromptTemplate.from_template(
        """Answer the question based ONLY on the provided university document context.
If the answer is not present, state that clearly.

Context:
{context}

Question: {question}
Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    while True:
        query = input("\nAsk a university question (or exit): ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        answer = rag_chain.invoke(query)
        print(f"\nAnswer: {answer}")

if __name__ == "__main__":
    main()
