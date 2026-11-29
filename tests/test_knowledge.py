from app.config import Settings
from app.knowledge import KnowledgeBase, OfflineHashEmbeddings, load_knowledge_documents


def test_knowledge_documents_load() -> None:
    settings = Settings(_env_file=None)
    documents = load_knowledge_documents(settings.knowledge_path)

    assert len(documents) >= 5
    assert all(document.page_content for document in documents)
    assert all(document.metadata["title"] for document in documents)


def test_offline_embeddings_are_deterministic() -> None:
    embeddings = OfflineHashEmbeddings(dimensions=64)

    first = embeddings.embed_query("LangChain RAG")
    second = embeddings.embed_query("LangChain RAG")

    assert first == second
    assert len(first) == 64
    assert first != embeddings.embed_query("完全不同的文本")


def test_knowledge_base_searches_local_documents() -> None:
    knowledge = KnowledgeBase(Settings(_env_file=None))

    results = knowledge.search("如何启动 FastAPI 服务")

    assert results
    assert any(
        "运行" in result.metadata.get("title", "")
        or "API" in result.metadata.get("title", "")
        for result in results
    )
