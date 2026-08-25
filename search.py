from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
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

query = input("Soru: ")
results = store.similarity_search_with_score(query, k=4)

for doc, score in results:
    src = doc.metadata.get("source", "?")
    page = doc.metadata.get("page", "?")
    print(f"\n--- {src} s.{page}  (skor: {score:.3f}) ---")
    print(doc.page_content[:400].replace("\n", " "))
