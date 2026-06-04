from __future__ import annotations

from collections import deque
from typing import Dict, List, Set

from langchain_core.documents import Document

from src.embeddings import create_embeddings
from src.utils import build_node_maps, docs_from_jsonl
from src.vectorstores import load_chroma, load_faiss, reciprocal_rank_fusion


class HierarchicalRetriever:
    def __init__(self, chunk_chroma, summary_chroma, chunk_faiss, summary_faiss, node_maps: Dict, cfg: dict):
        self.chunk_chroma = chunk_chroma
        self.summary_chroma = summary_chroma
        self.chunk_faiss = chunk_faiss
        self.summary_faiss = summary_faiss
        self.node_by_id = node_maps["by_id"]
        self.children = node_maps["children"]
        self.cfg = cfg

    def _summary_search(self, query: str) -> List[Document]:
        rcfg = self.cfg["retrieval"]
        chroma_results = self.summary_chroma.similarity_search_with_relevance_scores(query, k=rcfg["summary_top_k_chroma"])
        faiss_results = self.summary_faiss.similarity_search_with_score(query, k=rcfg["summary_top_k_faiss"])
        return reciprocal_rank_fusion([chroma_results, faiss_results], top_n=rcfg["summary_fused_top_k"])

    def _expand_to_chunks(self, summary_docs: List[Document]) -> List[Document]:
        rcfg = self.cfg["retrieval"]
        depth_limit = rcfg.get("candidate_child_expansion_depth", 3)
        fetch_limit = rcfg.get("child_fetch_limit_per_summary", 80)
        collected: List[Document] = []
        seen: Set[str] = set()

        for summary_doc in summary_docs:
            root_id = str(summary_doc.metadata.get("node_id", ""))
            if not root_id:
                continue
            queue = deque([(root_id, 0)])
            local_count = 0
            while queue and local_count < fetch_limit:
                node_id, depth = queue.popleft()
                for child_id in self.children.get(node_id, []):
                    if child_id in seen:
                        continue
                    child_doc = self.node_by_id.get(child_id)
                    if child_doc is None:
                        continue
                    seen.add(child_id)
                    if int(child_doc.metadata.get("level", 0)) == 0:
                        collected.append(child_doc)
                        local_count += 1
                    elif depth + 1 <= depth_limit:
                        queue.append((child_id, depth + 1))
        return collected

    def _rank_chunks(self, query: str, candidate_chunks: List[Document]) -> List[Document]:
        if not candidate_chunks:
            return []

        pool = min(self.cfg["retrieval"].get("chunk_candidate_pool", 80), len(candidate_chunks))
        ranked = self.chunk_faiss.similarity_search(query, k=pool, fetch_k=max(pool, 20))
        ranked_ids = {str(doc.metadata.get("node_id")): doc for doc in ranked}

        candidate_ranked: List[Document] = []
        seen = set()
        for doc in candidate_chunks:
            node_id = str(doc.metadata.get("node_id"))
            if node_id in ranked_ids and node_id not in seen:
                candidate_ranked.append(ranked_ids[node_id])
                seen.add(node_id)

        if len(candidate_ranked) < self.cfg["retrieval"]["final_top_k"]:
            for doc in candidate_chunks:
                node_id = str(doc.metadata.get("node_id"))
                if node_id not in seen:
                    candidate_ranked.append(doc)
                    seen.add(node_id)
        return candidate_ranked[: self.cfg["retrieval"]["final_top_k"]]

    def retrieve(self, query: str) -> Dict:
        summary_docs = self._summary_search(query)
        candidate_chunks = self._expand_to_chunks(summary_docs)
        final_chunks = self._rank_chunks(query, candidate_chunks)
        if self.cfg["retrieval"].get("include_summary_docs_in_context", True):
            keep = self.cfg["retrieval"].get("include_summary_docs_count", 2)
            context_docs = summary_docs[:keep] + final_chunks
        else:
            context_docs = final_chunks
        return {
            "summary_hits": summary_docs,
            "candidate_chunks": candidate_chunks,
            "final_chunks": final_chunks,
            "final_docs": context_docs[: self.cfg["retrieval"].get("max_context_docs", 8)],
        }


def load_retriever(cfg: dict) -> HierarchicalRetriever:
    embedding_model = create_embeddings(cfg)
    chunk_chroma = load_chroma(embedding_model, cfg["paths"]["chunk_chroma_dir"], "math_chunks")
    summary_chroma = load_chroma(embedding_model, cfg["paths"]["summary_chroma_dir"], "math_summaries")
    chunk_faiss = load_faiss(embedding_model, cfg["paths"]["chunk_faiss_dir"])
    summary_faiss = load_faiss(embedding_model, cfg["paths"]["summary_faiss_dir"])
    all_nodes = docs_from_jsonl(cfg["paths"]["nodes_jsonl"])
    return HierarchicalRetriever(chunk_chroma, summary_chroma, chunk_faiss, summary_faiss, build_node_maps(all_nodes), cfg)


def build_context(docs: List[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        blocks.append(
            f"[D{i}]\n"
            f"Kaynak: {doc.metadata.get('source', 'Bilinmeyen')}\n"
            f"Chunk: {doc.metadata.get('chunk_index', '-')}\n"
            f"Seviye: {doc.metadata.get('level', 0)}\n"
            f"Tür: {doc.metadata.get('node_type', 'chunk')}\n"
            f"İçerik:\n{doc.page_content}"
        )
    return "\n\n".join(blocks)
