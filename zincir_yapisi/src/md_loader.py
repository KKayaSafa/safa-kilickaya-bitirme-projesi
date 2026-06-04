from __future__ import annotations

from pathlib import Path
from typing import List
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils import clean_text

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt"}


def load_markdown_documents(source_dir: str) -> List[Document]:
    base = Path(source_dir)
    if not base.exists():
        raise FileNotFoundError(f"RAG kaynak klasörü bulunamadı: {source_dir}")

    paths = sorted([p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS])
    if not paths:
        raise FileNotFoundError(f".md/.txt dosyası bulunamadı: {source_dir}")

    docs: List[Document] = []
    for path in paths:
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path.relative_to(base)),
                    "absolute_path": str(path.resolve()),
                    "page": -1,
                    "node_type": "source_doc",
                },
            )
        )
    return docs


def chunk_documents(page_docs: List[Document], chunk_size: int, chunk_overlap: int, separators: List[str]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    chunks: List[Document] = []
    for doc in page_docs:
        split_texts = splitter.split_text(doc.page_content)
        for idx, text in enumerate(split_texts):
            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "node_id": f"chunk::{uuid.uuid4().hex}",
                    "chunk_index": idx,
                    "level": 0,
                    "node_type": "chunk",
                    "parent_id": None,
                }
            )
            chunks.append(Document(page_content=text, metadata=metadata))
    return chunks
