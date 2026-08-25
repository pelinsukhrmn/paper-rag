from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

store = QdrantVectorStore(
    client=QdrantClient(path="./qdrant_data"),
    collection_name="papers",
    embedding=embeddings,
)

llm = ChatOllama(model="llama3.1:8b", temperature=0)

query = input("Soru: ")
hits = store.similarity_search_with_score(query, k=4)

context = "\n\n".join(
    f"[{i+1}] ({doc.metadata['source']}, s.{doc.metadata['page']})\n{doc.page_content}"
    for i, (doc, _) in enumerate(hits)
)

prompt = f"""Answer the question using ONLY the context below.
Cite the source number in brackets after each claim, like [2].
If the context does not contain the answer, say "Not in the provided context."

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

print("\n" + llm.invoke(prompt).content)
print("\n--- kaynaklar ---")
for i, (doc, score) in enumerate(hits):
    print(f"[{i+1}] {doc.metadata['source']} s.{doc.metadata['page']} ({score:.3f})")