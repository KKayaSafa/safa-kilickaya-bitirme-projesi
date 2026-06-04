from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma


def _reset_dir(path: str) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def _sanitize_metadata_value(value: Any):
    if value is None:
        return None
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False) if value else None
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False) if value else None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def sanitize_documents_for_chroma(documents: List[Document]) -> List[Document]:
    out: List[Document] = []
    for doc in documents:
        metadata = {}
        for key, value in doc.metadata.items():
            clean_value = _sanitize_metadata_value(value)
            if clean_value is not None:
                metadata[key] = clean_value
        out.append(Document(page_content=doc.page_content, metadata=metadata))
    return out


def build_chroma(documents: List[Document], embedding_model, persist_dir: str, collection_name: str) -> Chroma:
    _reset_dir(persist_dir)
    return Chroma.from_documents(
        documents=sanitize_documents_for_chroma(documents),
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def build_faiss(documents: List[Document], embedding_model, persist_dir: str) -> FAISS:
    _reset_dir(persist_dir)
    store = FAISS.from_documents(documents, embedding_model)
    store.save_local(persist_dir)
    return store


def load_chroma(embedding_model, persist_dir: str, collection_name: str) -> Chroma:
    return Chroma(persist_directory=persist_dir, embedding_function=embedding_model, collection_name=collection_name)


def load_faiss(embedding_model, persist_dir: str) -> FAISS:
    return FAISS.load_local(persist_dir, embedding_model, allow_dangerous_deserialization=True)


def reciprocal_rank_fusion(result_lists: List[List[Tuple[Document, float]]], top_n: int) -> List[Document]:
    scored = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            if not item:
                continue
            doc = item[0]
            key = str(doc.metadata.get("node_id") or hash(doc.page_content))
            if key not in scored:
                scored[key] = {"doc": doc, "score": 0.0}
            scored[key]["score"] += 1.0 / (60 + rank)
    ordered = sorted(scored.values(), key=lambda x: x["score"], reverse=True)
    return [x["doc"] for x in ordered[:top_n]]
