from __future__ import annotations

import argparse
import copy
import os
import pickle
from typing import List

import faiss
import yaml
from sentence_transformers import SentenceTransformer

from src.build_pipeline import build_pipeline
from src.experiment_logger import save_experiment
from src.finetuned_model import build_question_generator


class FaissRaptorRetriever:
    def __init__(self, faiss_dir: str, embedding_model_name: str, top_k: int = 5):
        index_path = os.path.join(faiss_dir, "index.faiss")
        docs_path = os.path.join(faiss_dir, "docs.pkl")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index bulunamadı: {index_path}")
        if not os.path.exists(docs_path):
            raise FileNotFoundError(f"RAG metadata bulunamadı: {docs_path}")

        self.index = faiss.read_index(index_path)
        with open(docs_path, "rb") as f:
            self.docs = pickle.load(f)
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.top_k = top_k

    def retrieve(self, query: str) -> List[dict]:
        query_emb = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = self.index.search(query_emb, self.top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            doc = dict(self.docs[idx])
            doc["rank"] = rank
            doc["score"] = float(score)
            results.append(doc)
        return results


def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG + fine-tuned model + judge + opsiyonel görsel üretim zincirini tek sefer çalıştırır."
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--lesson", default="Matematik")
    parser.add_argument("--grade", default="9")
    parser.add_argument("--topic", default="Üslü Sayılar")
    parser.add_argument("--subtopic", default="Üslü Sayıların Tanımı ve Gösterimi")
    parser.add_argument("--difficulty", default="kolay", choices=["kolay", "orta", "zor"])
    parser.add_argument("--question-count", type=int, default=None)
    parser.add_argument("--visual-question-count", type=int, default=None)
    parser.add_argument("--choice-count", type=int, default=None)
    parser.add_argument("--generator-backend", choices=["local_peft", "openrouter"], default=None)
    parser.add_argument("--generator-openrouter-model", default=None)
    parser.add_argument(
        "--generate-visual",
        action="store_true",
        help="Modelin ürettiği Görsel Promptu alanlarını diffusion/openrouter backend ile gerçek görsele çevirir.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    rag_cfg = cfg["rag"]
    gen_cfg = cfg["generator"]
    visual_cfg = cfg.get("visual_questions", {})

    question_count = int(
        args.question_count
        if args.question_count is not None
        else visual_cfg.get("default_question_count", cfg.get("streamlit", {}).get("default_question_count", 5))
    )
    visual_question_count = int(
        args.visual_question_count
        if args.visual_question_count is not None
        else visual_cfg.get("default_count", cfg.get("streamlit", {}).get("default_visual_question_count", 0))
    )
    choice_count = int(
        args.choice_count
        if args.choice_count is not None
        else cfg.get("streamlit", {}).get("default_choice_count", 4)
    )

    retriever = FaissRaptorRetriever(
        faiss_dir=paths["faiss_dir"],
        embedding_model_name=rag_cfg["embedding_model"],
        top_k=int(rag_cfg.get("top_k", 5)),
    )
    pipeline_cfg = copy.deepcopy(cfg)
    if args.generator_backend:
        pipeline_cfg.setdefault("generator", {})["backend"] = args.generator_backend
    if args.generator_openrouter_model:
        pipeline_cfg.setdefault("generator", {}).setdefault("openrouter", {})["model"] = args.generator_openrouter_model
        pipeline_cfg["generator"]["model"] = args.generator_openrouter_model

    generator = build_question_generator(pipeline_cfg)

    if not args.generate_visual:
        # Görsel üretimi istenmiyorsa local diffusion modeli/API istemcisi yüklenmesin.
        pipeline_cfg.setdefault("diffusion", {})["enabled"] = False
        pipeline_cfg.setdefault("vlm_judge", {})["enabled"] = False

    pipeline = build_pipeline(pipeline_cfg, retriever, generator)
    result = pipeline.run(
        lesson=args.lesson,
        grade=args.grade,
        topic=args.topic,
        subtopic=args.subtopic,
        difficulty=args.difficulty,
        question_count=question_count,
        choice_count=choice_count,
        visual_question_count=visual_question_count,
        generate_visual=args.generate_visual,
    )

    experiment_paths = None
    if bool(cfg.get("experiments", {}).get("enabled", True)):
        experiment_paths = save_experiment(
            result=result,
            config=pipeline_cfg,
            inputs={
                "lesson": args.lesson,
                "grade": args.grade,
                "topic": args.topic,
                "subtopic": args.subtopic,
                "difficulty": args.difficulty,
                "question_count": question_count,
                "choice_count": choice_count,
                "visual_question_count": visual_question_count,
                "generate_visual": bool(args.generate_visual),
                "generator_provider": pipeline_cfg.get("generator", {}).get("backend"),
                "generator_model": (
                    pipeline_cfg.get("generator", {}).get("openrouter", {}).get("model")
                    if pipeline_cfg.get("generator", {}).get("backend") == "openrouter"
                    else pipeline_cfg.get("paths", {}).get("base_model_dir")
                ),
                "selected_image_backends": pipeline_cfg.get("diffusion", {}).get("selected_backends", []),
                "judge_provider": pipeline_cfg.get("judge", {}).get("provider"),
                "question_corrector_provider": pipeline_cfg.get("question_corrector", {}).get("provider"),
                "question_corrector_model": (
                    pipeline_cfg.get("question_corrector", {}).get("openrouter", {}).get("model")
                    if pipeline_cfg.get("question_corrector", {}).get("provider") == "openrouter"
                    else pipeline_cfg.get("question_corrector", {}).get("gemini", {}).get("model", pipeline_cfg.get("question_corrector", {}).get("model"))
                ),
                "vlm_judge_provider": pipeline_cfg.get("vlm_judge", {}).get("provider"),
            },
            timings=result.get("timings", {}),
            output_dir=cfg.get("experiments", {}).get("output_dir", "./experiments"),
        )

    print("\n" + "=" * 100)
    print("KULLANICI İSTEĞİ")
    print("=" * 100)
    print(result["user_request"])

    print("\n" + "=" * 100)
    print("SON SORU ÇIKTISI")
    print("=" * 100)
    print(result["generated_questions"])
    if result.get("correction_result") is not None:
        print("\n" + "=" * 100)
        print("SORU DÜZELTİCİ ÖZETİ")
        print("=" * 100)
        print(result.get("correction_result", {}).get("summary"))

    print("\n" + "=" * 100)
    print("GÖRSEL PROMPTLARI")
    print("=" * 100)
    for item in result.get("visual_items", []):
        print(f"\nSoru {item.get('question_number')}:")
        print(item.get("prompt", ""))
        if item.get("image_path"):
            print(f"Görsel: {item['image_path']}")

    print("\n" + "=" * 100)
    print("JUDGE ÇIKTISI")
    print("=" * 100)
    print(result.get("judge_result"))

    if experiment_paths:
        print("\n" + "=" * 100)
        print("EXPERIMENT ÇIKTISI")
        print("=" * 100)
        print(f"Klasör: {experiment_paths['experiment_dir']}")
        print(f"JSON: {experiment_paths['json_path']}")
        print(f"Summary CSV: {experiment_paths['summary_csv_path']}")
        print(f"Questions CSV: {experiment_paths['questions_csv_path']}")
        print(f"Soru sayfası HTML: {experiment_paths['question_page_path']}")

    print("\n" + "=" * 100)
    print("KAYNAK CHUNK'LAR")
    print("=" * 100)
    for doc in result.get("retrieved_docs", []):
        rank = doc.get("rank")
        score = doc.get("score", 0)
        filename = doc.get("filename", "")
        print(f"\n[D{rank}] skor={score:.4f} | {filename}")
        print(str(doc.get("text", ""))[:700])


if __name__ == "__main__":
    main()
