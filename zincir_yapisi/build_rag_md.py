import argparse
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_text_files(source_dir: str):
    source_path = Path(source_dir)

    if not source_path.exists():
        raise FileNotFoundError(f"RAG kaynak klasörü bulunamadı: {source_dir}")

    docs = []

    for path in source_path.rglob("*"):
        if path.suffix.lower() not in [".md", ".txt"]:
            continue

        text = path.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            continue

        docs.append(
            {
                "path": str(path),
                "filename": path.name,
                "text": text,
            }
        )

    return docs


def chunk_text(text: str, chunk_size: int, chunk_overlap: int):
    chunks = []

    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - chunk_overlap

        if start < 0:
            start = 0

        if start >= text_len:
            break

    return chunks


def build_chunks(docs, chunk_size: int, chunk_overlap: int):
    all_chunks = []

    for doc in docs:
        chunks = chunk_text(
            text=doc["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for i, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "id": len(all_chunks),
                    "source_path": doc["path"],
                    "filename": doc["filename"],
                    "chunk_index": i,
                    "text": chunk,
                }
            )

    return all_chunks


def build_faiss_index(chunks, embedding_model_name: str, faiss_dir: str):
    if not chunks:
        raise RuntimeError("Hiç chunk oluşmadı. data/md klasöründe .md veya .txt dosyası var mı?")

    os.makedirs(faiss_dir, exist_ok=True)

    print("Embedding modeli yükleniyor:", embedding_model_name)

    model = SentenceTransformer(embedding_model_name)

    texts = [chunk["text"] for chunk in chunks]

    print("Embedding hesaplanıyor. Chunk sayısı:", len(texts))

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = os.path.join(faiss_dir, "index.faiss")
    docs_path = os.path.join(faiss_dir, "docs.pkl")

    faiss.write_index(index, index_path)

    with open(docs_path, "wb") as f:
        pickle.dump(chunks, f)

    print("FAISS index kaydedildi:", index_path)
    print("Metadata kaydedildi:", docs_path)
    print("Toplam chunk:", len(chunks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    source_docs_dir = config["paths"]["source_docs_dir"]
    faiss_dir = config["paths"]["faiss_dir"]

    embedding_model = config["rag"].get(
        "embedding_model",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    chunk_size = int(config["rag"].get("chunk_size", 900))
    chunk_overlap = int(config["rag"].get("chunk_overlap", 150))

    print("=" * 80)
    print("RAG FAISS index oluşturma")
    print("=" * 80)
    print("Kaynak klasör:", source_docs_dir)
    print("FAISS klasörü:", faiss_dir)
    print("Embedding modeli:", embedding_model)
    print("Chunk size:", chunk_size)
    print("Chunk overlap:", chunk_overlap)
    print("=" * 80)

    docs = read_text_files(source_docs_dir)

    print("Okunan dosya sayısı:", len(docs))

    if not docs:
        raise RuntimeError(
            f"{source_docs_dir} içinde .md veya .txt dosyası bulunamadı."
        )

    chunks = build_chunks(
        docs=docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    build_faiss_index(
        chunks=chunks,
        embedding_model_name=embedding_model,
        faiss_dir=faiss_dir,
    )

    print("=" * 80)
    print("RAG index başarıyla oluşturuldu.")
    print("=" * 80)


if __name__ == "__main__":
    main()