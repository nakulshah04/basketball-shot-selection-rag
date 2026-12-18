"""Library baseline: LangChain + Chroma over Ollama embeddings."""

from langchain_chroma import Chroma

from backend.config import get_settings
from backend.rag.base import Hit
from backend.rag.embeddings import get_embeddings

settings = get_settings()


def get_vectordb():
    return Chroma(
        collection_name=settings.chroma_collection,
        persist_directory=str(settings.chroma_persist_dir),
        embedding_function=get_embeddings(),
    )


def get_retriever(k=5):
    return get_vectordb().as_retriever(search_kwargs={"k": k})


class ChromaRetriever:
    """Dense top-k from the persisted Chroma collection, behind the common interface."""

    name = "dense_chroma"

    def __init__(self):
        self.vectordb = get_vectordb()

    def search(self, query: str, k: int = 5, situation: dict | None = None) -> list[Hit]:
        results = self.vectordb.similarity_search_with_relevance_scores(query, k=k)
        return [
            Hit(id=str(doc.metadata.get("source_id", doc.id)), text=doc.page_content,
                metadata=dict(doc.metadata), score=float(score), retriever=self.name)
            for doc, score in results
        ]
