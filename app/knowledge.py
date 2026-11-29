import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings


class OfflineHashEmbeddings(Embeddings):
    """Deterministic local embeddings for a dependency-free demo RAG pipeline."""

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)
        grams = [
            normalized[index : index + 2]
            for index in range(len(normalized) - 1)
            if not normalized[index].isspace()
            and not normalized[index + 1].isspace()
        ]

        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in tokens + grams:
            digest = hashlib.blake2b(
                token.encode("utf-8"),
                digest_size=8,
            ).digest()
            bucket = int.from_bytes(digest, "little") % self.dimensions
            vector[bucket] += 1.0 if digest[0] & 1 else -1.0

        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass(frozen=True)
class KnowledgeItem:
    title: str
    source: str


def load_knowledge_documents(path: Path) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(f"Knowledge file not found: {path}")

    documents: list[Document] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {path.name} at line {line_number}"
            ) from exc

        title = str(record.get("title", f"Document {line_number}")).strip()
        content = str(record.get("content", "")).strip()
        if not content:
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "title": title,
                    "source": str(record.get("source", path.name)),
                },
            )
        )

    if not documents:
        raise ValueError(f"No usable knowledge documents found in {path}")
    return documents


class KnowledgeBase:
    def __init__(self, settings: Settings) -> None:
        documents = load_knowledge_documents(settings.knowledge_path)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        self.vector_store = Chroma.from_documents(
            chunks,
            OfflineHashEmbeddings(),
            collection_name=f"knowledge-{uuid4().hex[:12]}",
        )
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": settings.rag_top_k}
        )
        self.items = tuple(
            KnowledgeItem(
                title=str(document.metadata.get("title", "Untitled")),
                source=str(document.metadata.get("source", settings.knowledge_path.name)),
            )
            for document in documents
        )

    def search(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)
