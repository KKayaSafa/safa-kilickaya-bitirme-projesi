from __future__ import annotations

import math
import uuid
from typing import Dict, List, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from sklearn.cluster import KMeans


def embed_texts(embedding_model, texts: List[str]) -> np.ndarray:
    return np.array(embedding_model.embed_documents(texts), dtype=np.float32)


def choose_k(n_items: int, target_cluster_size: int, max_clusters: int) -> int:
    if n_items <= 2:
        return 2
    k = max(2, math.ceil(n_items / max(2, target_cluster_size)))
    return min(k, max_clusters, n_items)


def cluster_vectors(vectors: np.ndarray, k: int) -> np.ndarray:
    if len(vectors) < 2:
        return np.zeros(len(vectors), dtype=int)
    k = min(k, len(vectors))
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    return km.fit_predict(vectors)


def _make_summary_metadata(cluster_docs: List[Document], level: int, cluster_id: int) -> Dict:
    source_set = sorted({str(doc.metadata.get("source", "unknown")) for doc in cluster_docs})
    child_ids = [str(doc.metadata.get("node_id")) for doc in cluster_docs if doc.metadata.get("node_id")]
    return {
        "node_id": f"summary_l{level}::{uuid.uuid4().hex}",
        "source": " | ".join(source_set[:4]),
        "page": -1,
        "chunk_index": f"summary_{cluster_id}",
        "level": level,
        "node_type": "raptor_summary",
        "children_ids": child_ids,
        "children_count": len(child_ids),
        "child_sources": source_set,
        "parent_id": None,
    }


def build_raptor_tree(base_docs: List[Document], embedding_model, llm, cfg: dict) -> Tuple[List[Document], List[Document], List[Document]]:
    if not cfg["raptor"].get("enabled", True):
        return base_docs, base_docs, []

    prompt = PromptTemplate.from_template(cfg["raptor"]["summary_prompt"])
    summarizer = prompt | llm | StrOutputParser()

    all_nodes: List[Document] = list(base_docs)
    chunk_docs: List[Document] = list(base_docs)
    summary_docs: List[Document] = []
    current_docs: List[Document] = list(base_docs)

    levels = int(cfg["raptor"].get("levels", 3))
    min_cluster_size = int(cfg["raptor"].get("min_cluster_size", 2))
    target_cluster_size = int(cfg["raptor"].get("target_cluster_size", 5))
    max_clusters = int(cfg["raptor"].get("max_clusters_per_level", 18))
    max_context_chars = int(cfg["raptor"].get("summary_max_context_chars", 12000))

    for level in range(1, levels + 1):
        n_current = len(current_docs)
        if n_current < max(2, min_cluster_size):
            break

        vectors = embed_texts(embedding_model, [doc.page_content for doc in current_docs])
        k = choose_k(n_current, target_cluster_size, max_clusters)
        labels = cluster_vectors(vectors, k)

        new_docs: List[Document] = []
        for cluster_id in sorted(set(labels)):
            idxs = np.where(labels == cluster_id)[0].tolist()
            cluster_docs = [current_docs[i] for i in idxs]
            if len(cluster_docs) < min_cluster_size and n_current > min_cluster_size:
                continue

            context = "\n\n---\n\n".join(doc.page_content for doc in cluster_docs)[:max_context_chars]
            summary = summarizer.invoke({"context": context})
            metadata = _make_summary_metadata(cluster_docs, level, int(cluster_id))
            summary_doc = Document(page_content=summary, metadata=metadata)
            new_docs.append(summary_doc)

            parent_id = metadata["node_id"]
            for child_doc in cluster_docs:
                child_doc.metadata["parent_id"] = parent_id

        if not new_docs:
            break
        summary_docs.extend(new_docs)
        all_nodes.extend(new_docs)
        current_docs = new_docs
        print(f"RAPTOR level {level}: {len(new_docs)} summary node üretildi.")

    return all_nodes, chunk_docs, summary_docs
