import argparse
import copy
import json
import os
import pickle
import time
from pathlib import Path

import faiss
import streamlit as st
import yaml
from sentence_transformers import SentenceTransformer

from src.diffusion import build_backend_filename, build_diffusion_generators
from src.experiment_logger import (
    flatten_judge_for_csv,
    parse_question_records,
    render_question_page_html,
    save_experiment,
    zip_directory_bytes,
)
from src.finetuned_model import build_question_generator
from src.judge import build_llm_judge
from src.question_corrector import build_question_corrector
from src.question_pipeline import (
    build_visual_filename,
    clamp_visual_question_count,
    extract_visual_prompts,
)
from src.vlm_judge import build_vlm_judge


# ============================================================
# CONFIG
# ============================================================

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# SIMPLE RAG / RAPTOR-LIKE RETRIEVER
# ============================================================

class FaissRaptorRetriever:
    def __init__(
        self,
        faiss_dir: str,
        embedding_model_name: str,
        top_k: int = 5,
    ):
        self.faiss_dir = faiss_dir
        self.embedding_model_name = embedding_model_name
        self.top_k = top_k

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

    def retrieve(self, query: str):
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


# ============================================================
# PROMPT BUILDING
# ============================================================

def build_user_request(
    lesson: str,
    grade: str,
    topic: str,
    subtopic: str,
    difficulty: str,
    question_count: int,
    choice_count: int,
    visual_question_count: int = 0,
    force_visual_questions_first: bool = True,
):
    visual_question_count = clamp_visual_question_count(question_count, visual_question_count)

    if visual_question_count > 0:
        placement_rule = (
            f"İlk {visual_question_count} soru kesinlikle görsel içerikli olsun; kalan "
            "sorular kesinlikle görselsiz olsun."
            if force_visual_questions_first
            else f"Toplam {question_count} soru içinde tam olarak {visual_question_count} soru "
            "görsel içerikli olsun."
        )
        visual_instruction = f"""
Görsel İçerikli Soru Sayısı: {visual_question_count}

Görsel içerikli soru üretim sözleşmesi:
- {placement_rule}
- Görsel içerikli soru sayısı tam olarak {visual_question_count} olmalıdır; eksik veya fazla üretme.
- Görsel içerikli sorularda `Görsel: Evet` yaz.
- Görsel içermeyen sorularda `Görsel: Hayır` ve `Görsel Promptu: Yok` yaz.
- Görsel içerikli sorularda öğrencinin çözüm için görseli yorumlaması zorunlu olsun.
- Görsel yalnızca süsleme olmasın; soru verisinin bir kısmını taşısın.
- Soru metni görsele açıkça atıf yapsın: "Aşağıdaki görsele göre..." veya "Görseldeki düzeneğe göre..." gibi.
- Her görsel içerikli soru için `Görsel Promptu` alanında tek satırlık, doğrudan text-to-image modeline veya kod tabanlı görsel üreticiye verilebilir Türkçe bir prompt yaz.
- `Görsel Promptu` bir matematik çözümü değil, yalnızca görsel üretim talimatı olmalıdır.
- `Görsel Promptu` içinde "çöz", "hesapla", "cevabı bul", "adım adım çöz" gibi ifadeler kullanma.
- `Görsel Promptu` içinde doğru cevap, çözüm adımları, şıklar veya hangi şıkkın doğru olduğu bulunmasın.
- `Görsel Promptu` sade eğitim görseli, net etiketler, kısa Türkçe yazılar, açık arka plan ve gereksiz nesne olmaması gibi görsel kalite talimatları içersin.
- `Görsel Promptu` tek satır olsun; madde işareti veya çok satırlı açıklama yazma.
""".strip()
    else:
        visual_instruction = """
Görsel İçerikli Soru Sayısı: 0

Bu çalıştırmada görsel içerikli soru üretme. Her soru için `Görsel: Hayır` ve `Görsel Promptu: Yok` yaz.
""".strip()

    choice_format = (
        "A) ...\nB) ...\nC) ...\nD) ...\nE) ..."
        if int(choice_count) == 5
        else "A) ...\nB) ...\nC) ...\nD) ..."
    )

    return f"""
Ders: {lesson}
Sınıf: {grade}
Konu: {topic}
Alt Konu: {subtopic}
Zorluk: {difficulty}
Soru Sayısı: {question_count}
Şık Sayısı: {choice_count}
{visual_instruction}

Bu parametrelere göre tam olarak {question_count} adet {choice_count} şıklı çoktan seçmeli soru üret.
Cevapta yalnızca aşağıdaki formatta sorular bulunsun; format dışı açıklama yazma.

Her soru için zorunlu format:

Soru 1:
Görsel: Evet/Hayır
Görsel Promptu: Görsel içerikli ise tek satırlık görsel üretim promptu; değilse Yok
Soru Metni:
...
{choice_format}

Doğru Cevap:
...

Çözüm:
...

Zorluk Gerekçesi:
Bu sorunun neden {difficulty} olduğunu 1-2 cümleyle açıkla.
""".strip()

def build_rag_query(
    lesson: str,
    grade: str,
    topic: str,
    subtopic: str,
    difficulty: str,
):
    return f"{lesson} {grade}. sınıf {topic} {subtopic} {difficulty} seviye kazanım açıklama örnek soru"


def build_rag_context(retrieved_docs):
    parts = []

    for doc in retrieved_docs:
        rank = doc.get("rank", "")
        score = doc.get("score", 0)
        filename = doc.get("filename", "")
        source_path = doc.get("source_path", "")
        text = doc.get("text", "")

        parts.append(
            f"[Kaynak {rank} | skor={score:.4f} | dosya={filename}]\n"
            f"Yol: {source_path}\n"
            f"{text}"
        )

    return "\n\n".join(parts)



# ============================================================
# STREAMLIT CACHED LOADERS
# ============================================================

@st.cache_resource
def load_retriever_cached(faiss_dir: str, embedding_model_name: str, top_k: int):
    return FaissRaptorRetriever(
        faiss_dir=faiss_dir,
        embedding_model_name=embedding_model_name,
        top_k=top_k,
    )


@st.cache_resource
def load_generator_cached(config_json: str):
    return build_question_generator(json.loads(config_json))


@st.cache_resource
def load_judge_cached(config_json: str):
    return build_llm_judge(json.loads(config_json))


@st.cache_resource
def load_vlm_judge_cached(config_json: str):
    return build_vlm_judge(json.loads(config_json))


@st.cache_resource
def load_question_corrector_cached(config_json: str):
    return build_question_corrector(json.loads(config_json))


def list_local_diffusion_model_dirs(root_dir: str, current_model_dir: str | None = None):
    """Streamlit seçim kutusu için local diffusion klasörlerini listeler."""
    options = []
    root = Path(root_dir) if root_dir else None
    if root and root.exists() and root.is_dir():
        options = [str(p) for p in sorted(root.iterdir()) if p.is_dir()]
    if current_model_dir and current_model_dir not in options:
        options.insert(0, current_model_dir)
    return options


# ============================================================
# APP
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args, _ = parser.parse_known_args()

    config = load_config(args.config)

    st.set_page_config(
        page_title=config.get("streamlit", {}).get("title", "Math RAG Fine-tune"),
        layout="wide",
    )

    st.title(config.get("streamlit", {}).get("title", "Matematik RAG + Fine-tuned Gemma"))

    paths = config["paths"]
    rag_cfg = config["rag"]
    gen_cfg = config["generator"]
    judge_cfg = config.get("judge", {})
    diffusion_cfg = config.get("diffusion", {})
    question_corrector_cfg = config.get("question_corrector", {})
    vlm_cfg = config.get("vlm_judge", {})
    visual_cfg = config.get("visual_questions", {})
    exp_cfg = config.get("experiments", {})

    # ------------------------------------------------------------
    # SIDEBAR META
    # ------------------------------------------------------------

    st.sidebar.header("Sistem Ayarları")

    st.sidebar.markdown("### 1) Soru Üretici")
    st.sidebar.text(f"Provider: {gen_cfg.get('backend', 'local_peft')}")
    st.sidebar.text(f"Local base:\n{paths['base_model_dir']}")
    st.sidebar.text(f"Local adapter:\n{paths['adapter_dir']}")
    st.sidebar.text(f"OpenRouter model:\n{gen_cfg.get('openrouter', {}).get('model', '-')}")

    st.sidebar.markdown("### RAG / RAPTOR")
    st.sidebar.text(f"FAISS dir:\n{paths['faiss_dir']}")
    st.sidebar.text(f"Embedding:\n{rag_cfg['embedding_model']}")
    st.sidebar.text(f"top_k: {rag_cfg.get('top_k', 5)}")
    st.sidebar.text(f"chunk_size: {rag_cfg.get('chunk_size')}")
    st.sidebar.text(f"chunk_overlap: {rag_cfg.get('chunk_overlap')}")

    st.sidebar.markdown("### Judge")
    st.sidebar.text(f"Enabled: {judge_cfg.get('enabled', False)}")
    st.sidebar.text(f"Provider: {judge_cfg.get('provider', 'gemini')}")
    st.sidebar.text(f"Model: {judge_cfg.get('llm_model', 'gemini-2.5-flash')}")
    st.sidebar.text(f"API env: {judge_cfg.get('api_key_env', 'GEMINI_API_KEY')}")

    st.sidebar.markdown("### Soru Düzeltici")
    st.sidebar.text(f"Enabled: {question_corrector_cfg.get('enabled', False)}")
    st.sidebar.text(f"Provider: {question_corrector_cfg.get('provider', 'openrouter')}")

    st.sidebar.markdown("### Diffusion / Görsel")
    st.sidebar.text(f"Enabled: {diffusion_cfg.get('enabled', False)}")
    st.sidebar.text(f"Backend: {diffusion_cfg.get('backend', 'local_diffusers')}")
    if diffusion_cfg.get("backend") == "openrouter":
        st.sidebar.text(
            f"OpenRouter model:\n{diffusion_cfg.get('openrouter', {}).get('model', '-')}"
        )

    st.sidebar.markdown("### Görsel Soru Planı")
    st.sidebar.text(f"Default görsel soru: {visual_cfg.get('default_count', 0)}")
    st.sidebar.text(f"İlk N görsel: {visual_cfg.get('force_first_n', True)}")

    st.sidebar.markdown("### Experiment Logging")
    st.sidebar.text(f"Enabled: {exp_cfg.get('enabled', True)}")
    st.sidebar.text(f"Output dir:\n{exp_cfg.get('output_dir', './experiments')}")

    # ------------------------------------------------------------
    # INPUT FORM
    # ------------------------------------------------------------

    st.subheader("Soru Üretim Parametreleri")

    col1, col2, col3 = st.columns(3)

    with col1:
        lesson = st.text_input(
            "Ders",
            value=config.get("streamlit", {}).get("default_lesson", "Matematik"),
        )

        grade = st.text_input(
            "Sınıf",
            value=config.get("streamlit", {}).get("default_grade", "9"),
        )

    with col2:
        topic = st.text_input(
            "Konu",
            value=config.get("streamlit", {}).get("default_topic", "Üslü Sayılar"),
        )

        subtopic = st.text_input(
            "Alt Konu",
            value=config.get("streamlit", {}).get(
                "default_subtopic",
                "Üslü Sayıların Tanımı ve Gösterimi",
            ),
        )

    with col3:
        difficulty = st.selectbox(
            "Zorluk",
            ["kolay", "orta", "zor"],
            index=["kolay", "orta", "zor"].index(
                config.get("streamlit", {}).get("default_difficulty", "kolay")
            ),
        )

        question_count = st.number_input(
            "Soru Sayısı",
            min_value=1,
            max_value=20,
            value=int(
                visual_cfg.get(
                    "default_question_count",
                    config.get("streamlit", {}).get("default_question_count", 5),
                )
            ),
        )

        visual_question_count = st.number_input(
            "Görsel İçerikli Soru Sayısı",
            min_value=0,
            max_value=int(question_count),
            value=clamp_visual_question_count(
                int(question_count),
                int(
                    visual_cfg.get(
                        "default_count",
                        config.get("streamlit", {}).get("default_visual_question_count", 0),
                    )
                ),
            ),
            help="Bu değer soru üretici modele verilir. Model bu kadar soru için ayrıca Görsel Promptu üretir.",
        )

        choice_count = st.selectbox(
            "Şık Sayısı",
            [4, 5],
            index=0 if int(config.get("streamlit", {}).get("default_choice_count", 4)) == 4 else 1,
        )

        generate_visual = st.checkbox(
            "Görsel promptlarından gerçek görsel üret",
            value=bool(visual_cfg.get("default_generate_images", False)),
            help=(
                "Soru üretici modelin döndürdüğü Görsel Promptu alanları seçtiğin "
                "OpenRouter image, OpenRouter code ve/veya local Diffusers backend'leri ile görsele çevrilir."
            ),
        )

    st.subheader("Zincir Model Ayarları")

    generator_provider_options = ["local_peft", "openrouter"]
    generator_provider_default = str(gen_cfg.get("backend", "local_peft")).lower()
    if generator_provider_default not in generator_provider_options:
        generator_provider_default = "local_peft"

    judge_provider_options = ["gemini", "openrouter"]
    judge_provider_default = str(judge_cfg.get("provider", "gemini")).lower()
    if judge_provider_default not in judge_provider_options:
        judge_provider_default = "gemini"

    question_corrector_provider_options = ["gemini", "openrouter"]
    question_corrector_provider_default = str(question_corrector_cfg.get("provider", "openrouter")).lower()
    if question_corrector_provider_default not in question_corrector_provider_options:
        question_corrector_provider_default = "openrouter"

    vlm_provider_options = ["gemini", "openrouter"]
    vlm_provider_default = str(vlm_cfg.get("provider", "gemini")).lower()
    if vlm_provider_default not in vlm_provider_options:
        vlm_provider_default = "gemini"

    selected_defaults = diffusion_cfg.get("selected_backends") or diffusion_cfg.get("backends")
    if selected_defaults is None:
        selected_defaults = [diffusion_cfg.get("backend", "openrouter")]
    if isinstance(selected_defaults, str):
        selected_defaults = [selected_defaults]
    selected_defaults = {str(x).lower() for x in selected_defaults}
    default_use_openrouter_image = bool({"openrouter", "openrouter_api", "api"} & selected_defaults)
    default_use_local_image = bool({"local", "local_diffusers", "diffusers", "local_diffusion"} & selected_defaults)
    default_use_openrouter_code_image = bool({"openrouter_code", "code", "code_openrouter", "openrouter_code_image"} & selected_defaults)

    settings_col0, settings_col1, settings_col2, settings_col3 = st.columns(4)

    with settings_col0:
        with st.expander("1) Soru Üretici", expanded=True):
            generator_provider_ui = st.selectbox(
                "Soru üretici provider",
                generator_provider_options,
                index=generator_provider_options.index(generator_provider_default),
                key="generator_provider_ui",
                format_func=lambda x: "Local Gemma/Gemini 12B" if x == "local_peft" else "OpenRouter API",
                help="1. adımda soruları yerel fine-tuned 12B modelle veya OpenRouter API modeliyle üret.",
            )
            gen_local_cfg = gen_cfg.get("local", {}) or {}
            gen_openrouter_cfg = gen_cfg.get("openrouter", {}) or {}
            if generator_provider_ui == "local_peft":
                generator_base_model_ui = st.text_input(
                    "Local base model path",
                    value=gen_local_cfg.get("base_model_dir", paths.get("base_model_dir", "")),
                    key="generator_local_base_model_ui",
                )
                generator_adapter_ui = st.text_input(
                    "Local adapter path",
                    value=gen_local_cfg.get("adapter_dir", paths.get("adapter_dir", "")),
                    key="generator_local_adapter_ui",
                )
                generator_api_key_env_ui = ""
                generator_openrouter_model_ui = ""
            else:
                generator_openrouter_model_ui = st.text_input(
                    "OpenRouter question model",
                    value=gen_openrouter_cfg.get("model", "google/gemini-3.5-flash"),
                    key="generator_openrouter_model_ui",
                )
                generator_api_key_env_ui = st.text_input(
                    "OpenRouter API env",
                    value=gen_openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                    key="generator_openrouter_env_ui",
                )
                generator_base_model_ui = paths.get("base_model_dir", "")
                generator_adapter_ui = paths.get("adapter_dir", "")

            generator_temperature_ui = st.number_input(
                "Generator temperature",
                min_value=0.0,
                max_value=2.0,
                value=float(gen_cfg.get("temperature", 0.7)),
                step=0.05,
                key="generator_temperature_ui",
            )
            generator_max_tokens_ui = st.number_input(
                "Generator max tokens",
                min_value=256,
                max_value=65535,
                value=int(
                    (gen_openrouter_cfg.get("max_new_tokens") if generator_provider_ui == "openrouter" else gen_local_cfg.get("max_new_tokens"))
                    or gen_cfg.get("max_new_tokens", 2400)
                ),
                step=256,
                key="generator_max_tokens_ui",
                help="OpenRouter modellerinde uzun çoklu soru çıktıları için 20K+ değerler denenebilir. Gerçek üst sınır seçilen modele bağlıdır.",
            )

    with settings_col1:
        with st.expander("2) LLM Judge", expanded=False):
            judge_enabled_ui = st.checkbox(
                "LLM Judge çalıştır",
                value=bool(judge_cfg.get("enabled", False)),
                key="judge_enabled_ui",
            )
            judge_provider_ui = st.selectbox(
                "Judge provider",
                judge_provider_options,
                index=judge_provider_options.index(judge_provider_default),
                key="judge_provider_ui",
                help="2. adımda soru kalite değerlendirmesi için Gemini API veya OpenRouter API seç.",
            )
            judge_gemini_cfg = judge_cfg.get("gemini", {}) or {}
            judge_openrouter_cfg = judge_cfg.get("openrouter", {}) or {}
            if judge_provider_ui == "gemini":
                judge_model_ui = st.text_input(
                    "Gemini Judge model",
                    value=judge_gemini_cfg.get("model", judge_cfg.get("llm_model", judge_cfg.get("model", "gemini-2.5-flash"))),
                    key="judge_gemini_model_ui",
                )
                judge_api_key_env_ui = st.text_input(
                    "Gemini API env",
                    value=judge_gemini_cfg.get("api_key_env", judge_cfg.get("api_key_env", "GEMINI_API_KEY")),
                    key="judge_gemini_env_ui",
                )
            else:
                judge_model_ui = st.text_input(
                    "OpenRouter Judge model",
                    value=judge_openrouter_cfg.get("model", "google/gemini-3.5-flash"),
                    key="judge_openrouter_model_ui",
                )
                judge_api_key_env_ui = st.text_input(
                    "OpenRouter API env",
                    value=judge_openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                    key="judge_openrouter_env_ui",
                )

    with settings_col2:
        with st.expander("3) Görsel Üretimi", expanded=bool(generate_visual)):
            use_openrouter_image = st.checkbox(
                "OpenRouter API ile görsel üret",
                value=default_use_openrouter_image,
                disabled=not bool(generate_visual),
                key="use_openrouter_image",
            )
            use_local_image = st.checkbox(
                "Local Diffusers ile görsel üret",
                value=default_use_local_image,
                disabled=not bool(generate_visual),
                key="use_local_image",
            )
            use_openrouter_code_image = st.checkbox(
                "OpenRouter ile kod yazdırarak görsel üret",
                value=default_use_openrouter_code_image,
                disabled=not bool(generate_visual),
                key="use_openrouter_code_image",
                help="Text-to-image yerine OpenRouter modeli Python/matplotlib kodu veya SVG üretir; çıktı render edilerek görsel elde edilir.",
            )

            openrouter_img_cfg = diffusion_cfg.get("openrouter", {}) or {}
            openrouter_image_model_ui = st.text_input(
                "OpenRouter image model",
                value=openrouter_img_cfg.get("model", "black-forest-labs/flux.2-pro"),
                disabled=not (generate_visual and use_openrouter_image),
                key="openrouter_image_model_ui",
            )
            openrouter_modalities_text = st.text_input(
                "OpenRouter modalities",
                value=", ".join(openrouter_img_cfg.get("modalities", ["image"])),
                disabled=not (generate_visual and use_openrouter_image),
                help="Flux gibi image-only modeller için image; Gemini image modelleri için image, text yaz.",
                key="openrouter_modalities_ui",
            )
            openrouter_aspect_ratio_ui = st.text_input(
                "Aspect ratio",
                value=openrouter_img_cfg.get("aspect_ratio", "1:1"),
                disabled=not (generate_visual and use_openrouter_image),
                key="openrouter_aspect_ratio_ui",
            )
            openrouter_image_size_ui = st.text_input(
                "Image size",
                value=openrouter_img_cfg.get("image_size", "1K"),
                disabled=not (generate_visual and use_openrouter_image),
                key="openrouter_image_size_ui",
            )

            openrouter_code_cfg = diffusion_cfg.get("openrouter_code", {}) or {}
            openrouter_code_model_ui = st.text_input(
                "OpenRouter code visual model",
                value=openrouter_code_cfg.get("model", "google/gemini-3.5-flash"),
                disabled=not (generate_visual and use_openrouter_code_image),
                key="openrouter_code_model_ui",
            )
            openrouter_code_env_ui = st.text_input(
                "OpenRouter code API env",
                value=openrouter_code_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                disabled=not (generate_visual and use_openrouter_code_image),
                key="openrouter_code_env_ui",
            )
            openrouter_code_timeout_ui = st.number_input(
                "Code execution timeout sn",
                min_value=5,
                max_value=180,
                value=int(openrouter_code_cfg.get("execution_timeout_seconds", 30)),
                step=5,
                disabled=not (generate_visual and use_openrouter_code_image),
                key="openrouter_code_timeout_ui",
            )

            local_cfg = diffusion_cfg.get("local", {}) or {}
            local_models_root_default = local_cfg.get("models_root", "D:/models/diffusion")
            local_models_root_ui = st.text_input(
                "Local diffusion modelleri klasörü",
                value=local_models_root_default,
                disabled=not (generate_visual and use_local_image),
                key="local_models_root_ui",
            )
            current_local_model = local_cfg.get("model_dir") or paths.get("diffusion_model_dir")
            local_model_options = list_local_diffusion_model_dirs(local_models_root_ui, current_local_model)
            if local_model_options:
                default_local_index = 0
                if current_local_model in local_model_options:
                    default_local_index = local_model_options.index(current_local_model)
                local_model_dir_ui = st.selectbox(
                    "Local diffusion model",
                    local_model_options,
                    index=default_local_index,
                    format_func=lambda x: Path(x).name or x,
                    disabled=not (generate_visual and use_local_image),
                    key="local_model_dir_select_ui",
                )
            else:
                local_model_dir_ui = st.text_input(
                    "Local diffusion model path",
                    value=current_local_model or "D:/models/diffusion/model_adi",
                    disabled=not (generate_visual and use_local_image),
                    key="local_model_dir_text_ui",
                )

    with settings_col3:
        with st.expander("4) VLM Judge", expanded=False):
            vlm_enabled_ui = st.checkbox(
                "VLM Judge çalıştır",
                value=bool(vlm_cfg.get("enabled", False)),
                key="vlm_enabled_ui",
                help="Görsel üretildikten sonra görsel-soru uyumunu değerlendirir.",
            )
            vlm_provider_ui = st.selectbox(
                "VLM Judge provider",
                vlm_provider_options,
                index=vlm_provider_options.index(vlm_provider_default),
                key="vlm_provider_ui",
            )
            vlm_gemini_cfg = vlm_cfg.get("gemini", {}) or {}
            vlm_openrouter_cfg = vlm_cfg.get("openrouter", {}) or {}
            if vlm_provider_ui == "gemini":
                vlm_model_ui = st.text_input(
                    "Gemini VLM model",
                    value=vlm_gemini_cfg.get("model", vlm_cfg.get("model", "gemini-2.5-flash")),
                    key="vlm_gemini_model_ui",
                )
                vlm_api_key_env_ui = st.text_input(
                    "Gemini API env",
                    value=vlm_gemini_cfg.get("api_key_env", vlm_cfg.get("api_key_env", "GEMINI_API_KEY")),
                    key="vlm_gemini_env_ui",
                )
            else:
                vlm_model_ui = st.text_input(
                    "OpenRouter VLM model",
                    value=vlm_openrouter_cfg.get("model", "google/gemini-3.5-flash"),
                    key="vlm_openrouter_model_ui",
                )
                vlm_api_key_env_ui = st.text_input(
                    "OpenRouter API env",
                    value=vlm_openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                    key="vlm_openrouter_env_ui",
                )

    with st.expander("5) Soru Metni Düzeltici", expanded=False):
        question_corrector_enabled_ui = st.checkbox(
            "Soru düzeltici halkasını çalıştır",
            value=bool(question_corrector_cfg.get("enabled", True)),
            key="question_corrector_enabled_ui",
            help=(
                "LLM Judge çıktısını da kullanarak soru metni, şıklar, doğru cevap harfi, "
                "çözüm ve format hatalarını son kez düzeltir."
            ),
        )
        question_corrector_provider_ui = st.selectbox(
            "Soru düzeltici provider",
            question_corrector_provider_options,
            index=question_corrector_provider_options.index(question_corrector_provider_default),
            key="question_corrector_provider_ui",
        )
        qc_gemini_cfg = question_corrector_cfg.get("gemini", {}) or {}
        qc_openrouter_cfg = question_corrector_cfg.get("openrouter", {}) or {}
        if question_corrector_provider_ui == "gemini":
            question_corrector_model_ui = st.text_input(
                "Gemini corrector model",
                value=qc_gemini_cfg.get("model", question_corrector_cfg.get("model", "gemini-2.5-flash")),
                key="question_corrector_gemini_model_ui",
            )
            question_corrector_api_key_env_ui = st.text_input(
                "Gemini API env",
                value=qc_gemini_cfg.get("api_key_env", question_corrector_cfg.get("api_key_env", "GEMINI_API_KEY")),
                key="question_corrector_gemini_env_ui",
            )
        else:
            question_corrector_model_ui = st.text_input(
                "OpenRouter corrector model",
                value=qc_openrouter_cfg.get("model", "google/gemini-2.5-flash"),
                key="question_corrector_openrouter_model_ui",
            )
            question_corrector_api_key_env_ui = st.text_input(
                "OpenRouter API env",
                value=qc_openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                key="question_corrector_openrouter_env_ui",
            )
        question_corrector_max_tokens_ui = st.number_input(
            "Corrector max tokens",
            min_value=1024,
            max_value=65535,
            value=int(
                (qc_openrouter_cfg.get("max_tokens") if question_corrector_provider_ui == "openrouter" else question_corrector_cfg.get("max_tokens"))
                or 12000
            ),
            step=512,
            key="question_corrector_max_tokens_ui",
        )
        question_corrector_temperature_ui = st.number_input(
            "Corrector temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(question_corrector_cfg.get("temperature", 0.0)),
            step=0.05,
            key="question_corrector_temperature_ui",
        )
        question_corrector_system_prompt_ui = st.text_area(
            "Soru düzeltici system prompt",
            value=question_corrector_cfg.get("system_prompt", ""),
            height=300,
            key="question_corrector_system_prompt_ui",
        )

    default_local_system_prompt = (
        gen_local_cfg.get("system_prompt")
        or gen_cfg.get("local_system_prompt")
        or gen_cfg.get("system_prompt", "")
    )
    default_openrouter_system_prompt = (
        gen_openrouter_cfg.get("system_prompt")
        or gen_cfg.get("openrouter_system_prompt")
        or gen_cfg.get("system_prompt", "")
    )

    with st.expander("Soru üretici system promptları", expanded=False):
        st.caption(
            "Local ve OpenRouter soru üretici için ayrı system prompt kullanılır. "
            "Çalıştırma sırasında seçilen provider'a ait prompt modele gönderilir."
        )
        prompt_col1, prompt_col2 = st.columns(2)
        with prompt_col1:
            generator_local_system_prompt_ui = st.text_area(
                "Local fine-tuned model system prompt",
                value=default_local_system_prompt,
                height=360,
                key="generator_local_system_prompt_ui",
                help="Local Gemma/Gemini 12B + LoRA seçildiğinde bu system prompt kullanılır.",
            )
        with prompt_col2:
            generator_openrouter_system_prompt_ui = st.text_area(
                "OpenRouter question model system prompt",
                value=default_openrouter_system_prompt,
                height=360,
                key="generator_openrouter_system_prompt_ui",
                help="OpenRouter API ile soru üretimi seçildiğinde bu daha ayrıntılı system prompt kullanılır.",
            )

    run_button = st.button("RAG + Soru Üretici + Judge Zincirini Çalıştır", type="primary")

    if not run_button:
        st.info("Parametreleri girip butona basınca sistem çıktısı burada görünecek.")
        return

    selected_image_backends = []
    if bool(generate_visual):
        if bool(use_openrouter_image):
            selected_image_backends.append("openrouter")
        if bool(use_local_image):
            selected_image_backends.append("local_diffusers")
        if bool(use_openrouter_code_image):
            selected_image_backends.append("openrouter_code")
        if int(visual_question_count) > 0 and not selected_image_backends:
            st.error(
                "Görsel üretimini işaretledin ama 3. adımda hiçbir görsel üretim backend'i seçmedin. "
                "OpenRouter API, Local Diffusers, OpenRouter kod görseli veya bunların birden fazlasını seçmelisin."
            )
            return

    runtime_config = copy.deepcopy(config)
    runtime_config.setdefault("generator", {})["backend"] = generator_provider_ui
    runtime_config["generator"]["temperature"] = float(generator_temperature_ui)
    runtime_config["generator"]["max_new_tokens"] = int(generator_max_tokens_ui)
    runtime_config["generator"]["local_system_prompt"] = generator_local_system_prompt_ui
    runtime_config["generator"]["openrouter_system_prompt"] = generator_openrouter_system_prompt_ui
    runtime_config["generator"].setdefault("local", {})["system_prompt"] = generator_local_system_prompt_ui
    runtime_config["generator"].setdefault("openrouter", {})["system_prompt"] = generator_openrouter_system_prompt_ui
    if generator_provider_ui == "local_peft":
        runtime_config["generator"].setdefault("local", {})["base_model_dir"] = generator_base_model_ui
        runtime_config["generator"].setdefault("local", {})["adapter_dir"] = generator_adapter_ui
        runtime_config["generator"].setdefault("local", {})["max_new_tokens"] = int(generator_max_tokens_ui)
        runtime_config.setdefault("paths", {})["base_model_dir"] = generator_base_model_ui
        runtime_config.setdefault("paths", {})["adapter_dir"] = generator_adapter_ui
    else:
        runtime_config["generator"].setdefault("openrouter", {})["model"] = generator_openrouter_model_ui
        runtime_config["generator"].setdefault("openrouter", {})["api_key_env"] = generator_api_key_env_ui
        runtime_config["generator"].setdefault("openrouter", {})["max_new_tokens"] = int(generator_max_tokens_ui)
        runtime_config["generator"]["model"] = generator_openrouter_model_ui

    runtime_config.setdefault("judge", {})["enabled"] = bool(judge_enabled_ui)
    runtime_config.setdefault("judge", {})["provider"] = judge_provider_ui
    if judge_provider_ui == "gemini":
        runtime_config["judge"].setdefault("gemini", {})["model"] = judge_model_ui
        runtime_config["judge"].setdefault("gemini", {})["api_key_env"] = judge_api_key_env_ui
        runtime_config["judge"]["llm_model"] = judge_model_ui
        runtime_config["judge"]["api_key_env"] = judge_api_key_env_ui
    else:
        runtime_config["judge"].setdefault("openrouter", {})["model"] = judge_model_ui
        runtime_config["judge"].setdefault("openrouter", {})["api_key_env"] = judge_api_key_env_ui

    runtime_config.setdefault("question_corrector", {})["enabled"] = bool(question_corrector_enabled_ui)
    runtime_config["question_corrector"]["provider"] = question_corrector_provider_ui
    runtime_config["question_corrector"]["system_prompt"] = question_corrector_system_prompt_ui
    runtime_config["question_corrector"]["temperature"] = float(question_corrector_temperature_ui)
    runtime_config["question_corrector"]["max_tokens"] = int(question_corrector_max_tokens_ui)
    if question_corrector_provider_ui == "gemini":
        runtime_config["question_corrector"].setdefault("gemini", {})["model"] = question_corrector_model_ui
        runtime_config["question_corrector"].setdefault("gemini", {})["api_key_env"] = question_corrector_api_key_env_ui
        runtime_config["question_corrector"]["model"] = question_corrector_model_ui
        runtime_config["question_corrector"]["api_key_env"] = question_corrector_api_key_env_ui
    else:
        runtime_config["question_corrector"].setdefault("openrouter", {})["model"] = question_corrector_model_ui
        runtime_config["question_corrector"].setdefault("openrouter", {})["api_key_env"] = question_corrector_api_key_env_ui
        runtime_config["question_corrector"].setdefault("openrouter", {})["max_tokens"] = int(question_corrector_max_tokens_ui)

    runtime_config.setdefault("vlm_judge", {})["enabled"] = bool(vlm_enabled_ui and generate_visual)
    runtime_config.setdefault("vlm_judge", {})["provider"] = vlm_provider_ui
    if vlm_provider_ui == "gemini":
        runtime_config["vlm_judge"].setdefault("gemini", {})["model"] = vlm_model_ui
        runtime_config["vlm_judge"].setdefault("gemini", {})["api_key_env"] = vlm_api_key_env_ui
        runtime_config["vlm_judge"]["model"] = vlm_model_ui
        runtime_config["vlm_judge"]["api_key_env"] = vlm_api_key_env_ui
    else:
        runtime_config["vlm_judge"].setdefault("openrouter", {})["model"] = vlm_model_ui
        runtime_config["vlm_judge"].setdefault("openrouter", {})["api_key_env"] = vlm_api_key_env_ui

    runtime_config.setdefault("diffusion", {})["enabled"] = bool(generate_visual and selected_image_backends)
    runtime_config["diffusion"]["selected_backends"] = selected_image_backends
    runtime_config["diffusion"]["backend"] = selected_image_backends[0] if selected_image_backends else runtime_config["diffusion"].get("backend", "openrouter")
    runtime_config["diffusion"].setdefault("openrouter", {})["model"] = openrouter_image_model_ui
    runtime_config["diffusion"].setdefault("openrouter", {})["modalities"] = [
        part.strip() for part in str(openrouter_modalities_text).split(",") if part.strip()
    ] or ["image"]
    runtime_config["diffusion"]["openrouter"]["aspect_ratio"] = openrouter_aspect_ratio_ui
    runtime_config["diffusion"]["openrouter"]["image_size"] = openrouter_image_size_ui
    runtime_config["diffusion"].setdefault("openrouter_code", {})["model"] = openrouter_code_model_ui
    runtime_config["diffusion"]["openrouter_code"]["api_key_env"] = openrouter_code_env_ui
    runtime_config["diffusion"]["openrouter_code"]["execution_timeout_seconds"] = int(openrouter_code_timeout_ui)
    runtime_config["diffusion"].setdefault("local", {})["models_root"] = local_models_root_ui
    runtime_config["diffusion"]["local"]["model_dir"] = local_model_dir_ui
    runtime_config.setdefault("paths", {})["diffusion_model_dir"] = local_model_dir_ui

    # Aşağıda artık dosyadaki statik config yerine Streamlit'te seçilen runtime_config kullanılır.
    judge_cfg = runtime_config.get("judge", {})
    question_corrector_cfg = runtime_config.get("question_corrector", {})
    diffusion_cfg = runtime_config.get("diffusion", {})
    vlm_cfg = runtime_config.get("vlm_judge", {})

    # ------------------------------------------------------------
    # RUN PIPELINE
    # ------------------------------------------------------------

    total_start = time.time()

    with st.spinner("RAG/RAPTOR retriever yükleniyor..."):
        retriever = load_retriever_cached(
            faiss_dir=paths["faiss_dir"],
            embedding_model_name=rag_cfg["embedding_model"],
            top_k=int(rag_cfg.get("top_k", 5)),
        )

    generator_label = "OpenRouter" if runtime_config.get("generator", {}).get("backend") == "openrouter" else "Local Gemma/Gemini 12B"
    with st.spinner(f"{generator_label} soru üretici hazırlanıyor... Yerel model seçiliyse ilk yükleme uzun sürebilir."):
        generator = load_generator_cached(json.dumps(runtime_config, ensure_ascii=False, sort_keys=True))


    judge = None
    if judge_cfg.get("enabled", False):
        with st.spinner(f"{judge_cfg.get('provider', 'gemini')} LLM Judge hazırlanıyor..."):
            judge = load_judge_cached(json.dumps(runtime_config, ensure_ascii=False, sort_keys=True))

    question_corrector = None
    if question_corrector_cfg.get("enabled", False):
        with st.spinner(f"{question_corrector_cfg.get('provider', 'openrouter')} soru düzeltici hazırlanıyor..."):
            question_corrector = load_question_corrector_cached(json.dumps(runtime_config, ensure_ascii=False, sort_keys=True))

    user_request = build_user_request(
        lesson=lesson,
        grade=grade,
        topic=topic,
        subtopic=subtopic,
        difficulty=difficulty,
        question_count=int(question_count),
        choice_count=int(choice_count),
        visual_question_count=int(visual_question_count),
        force_visual_questions_first=bool(visual_cfg.get("force_first_n", True)),
    )

    rag_query = build_rag_query(
        lesson=lesson,
        grade=grade,
        topic=topic,
        subtopic=subtopic,
        difficulty=difficulty,
    )

    with st.spinner("RAG/RAPTOR ile 5 chunk getiriliyor..."):
        rag_start = time.time()
        retrieved_docs = retriever.retrieve(rag_query)
        rag_seconds = time.time() - rag_start

    rag_context = build_rag_context(retrieved_docs)

    with st.spinner(f"{generator_label} soru üretiyor..."):
        gen_start = time.time()
        generated_questions = generator.generate(
            user_request=user_request,
            rag_context=rag_context,
        )
        gen_seconds = time.time() - gen_start

    original_generated_questions = generated_questions

    judge_result = None
    judge_seconds = None

    if judge is not None:
        with st.spinner(f"{judge_cfg.get('provider', 'gemini')} LLM Judge çıktıyı değerlendiriyor..."):
            judge_start = time.time()
            judge_result = judge.judge(
                user_request=user_request,
                rag_context=rag_context,
                generated_questions=generated_questions,
            )
            judge_seconds = time.time() - judge_start

    correction_result = None
    correction_seconds = None
    if question_corrector is not None:
        with st.spinner(f"{question_corrector_cfg.get('provider', 'openrouter')} soru düzeltici son kontrol yapıyor..."):
            correction_start = time.time()
            correction_result = question_corrector.correct(
                user_request=user_request,
                rag_context=rag_context,
                generated_questions=generated_questions,
                judge_result=judge_result,
            )
            corrected_questions = str(correction_result.get("corrected_questions") or "").strip()
            if corrected_questions:
                generated_questions = corrected_questions
            correction_seconds = time.time() - correction_start

    visual_items = extract_visual_prompts(generated_questions)

    image_paths = []
    vlm_results = []
    diffusion_seconds = None
    vlm_seconds = None

    if generate_visual and diffusion_cfg.get("enabled", False) and visual_items:
        with st.spinner("Diffusion görsel üretim halkası çalışıyor..."):
            diffusion_start = time.time()
            diffusion_generators = build_diffusion_generators(runtime_config)
            generation_kwargs = dict(diffusion_cfg.get("generation_kwargs", {}))
            filename_template = diffusion_cfg.get("filename_template") or diffusion_cfg.get(
                "filename", "math_visual_q{question_number}.png"
            )
            multi_backend = len(diffusion_generators) > 1

            for idx, item in enumerate(visual_items, start=1):
                item.setdefault("images", [])
                base_filename = build_visual_filename(
                    template=filename_template,
                    question_number=int(item.get("question_number") or idx),
                    index=idx,
                )
                for backend_name, diffusion_generator in diffusion_generators.items():
                    filename = build_backend_filename(base_filename, backend_name, multi_backend=multi_backend)
                    image_path = diffusion_generator.generate(
                        prompt=item["prompt"],
                        filename=filename,
                        negative_prompt=diffusion_cfg.get("negative_prompt"),
                        width=int(diffusion_cfg.get("width", 1024)),
                        height=int(diffusion_cfg.get("height", 1024)),
                        num_inference_steps=int(diffusion_cfg.get("num_inference_steps", 30)),
                        guidance_scale=float(diffusion_cfg.get("guidance_scale", 7.0)),
                        seed=diffusion_cfg.get("seed"),
                        **generation_kwargs,
                    )
                    image_record = {
                        "backend": backend_name,
                        "model": getattr(diffusion_generator, "model", getattr(diffusion_generator, "model_dir", None)),
                        "image_path": image_path,
                        "code_path": getattr(diffusion_generator, "last_code_path", None),
                        "language": getattr(diffusion_generator, "last_language", None),
                    }
                    item["images"].append(image_record)
                    if not item.get("image_path"):
                        item["image_path"] = image_path
                    image_paths.append(image_path)

            diffusion_seconds = time.time() - diffusion_start

        if vlm_cfg.get("enabled", False) and image_paths:
            with st.spinner(f"{vlm_cfg.get('provider', 'gemini')} VLM Judge görselleri değerlendiriyor..."):
                vlm_start = time.time()
                vlm_judge = load_vlm_judge_cached(json.dumps(runtime_config, ensure_ascii=False, sort_keys=True))
                for item in visual_items:
                    for image_record in item.get("images", []):
                        image_path = image_record.get("image_path")
                        if not image_path:
                            continue
                        vlm_result = vlm_judge.judge_image(
                            image_path=image_path,
                            question_text=item.get("question_text") or generated_questions,
                            expected_purpose=(
                                f"{item.get('question_number')}. görsel içerikli matematik sorusunun "
                                f"{image_record.get('backend')} backend'i ile üretilmiş eğitim görseli"
                            ),
                        )
                        vlm_result["image_path"] = image_path
                        vlm_result["image_backend"] = image_record.get("backend")
                        image_record["vlm_result"] = vlm_result
                        if item.get("vlm_result") is None:
                            item["vlm_result"] = vlm_result
                        vlm_results.append(vlm_result)
                vlm_seconds = time.time() - vlm_start

    total_seconds = time.time() - total_start

    pipeline_result = {
        "user_request": user_request,
        "rag_context": rag_context,
        "retrieved_docs": retrieved_docs,
        "generated_questions": generated_questions,
        "original_generated_questions": original_generated_questions,
        "correction_result": correction_result,
        "judge_result": judge_result,
        "visual_question_count": int(visual_question_count),
        "visual_items": visual_items,
        "diffusion_prompts": [item.get("prompt", "") for item in visual_items],
        "image_paths": image_paths,
        "image_path": image_paths[0] if image_paths else None,
        "vlm_results": vlm_results,
        "vlm_result": vlm_results[0] if vlm_results else None,
    }
    run_inputs = {
        "lesson": lesson,
        "grade": grade,
        "topic": topic,
        "subtopic": subtopic,
        "difficulty": difficulty,
        "question_count": int(question_count),
        "choice_count": int(choice_count),
        "visual_question_count": int(visual_question_count),
        "generate_visual": bool(generate_visual),
        "generator_provider": runtime_config.get("generator", {}).get("backend"),
        "generator_model": (
            runtime_config.get("generator", {}).get("openrouter", {}).get("model")
            if runtime_config.get("generator", {}).get("backend") == "openrouter"
            else runtime_config.get("paths", {}).get("base_model_dir")
        ),
        "selected_image_backends": selected_image_backends,
        "judge_provider": judge_cfg.get("provider"),
        "question_corrector_provider": question_corrector_cfg.get("provider"),
        "question_corrector_model": (
            question_corrector_cfg.get("openrouter", {}).get("model")
            if question_corrector_cfg.get("provider") == "openrouter"
            else question_corrector_cfg.get("gemini", {}).get("model", question_corrector_cfg.get("model"))
        ),
        "vlm_judge_provider": vlm_cfg.get("provider"),
    }
    timings = {
        "rag_seconds": round(rag_seconds, 3),
        "generation_seconds": round(gen_seconds, 3),
        "judge_seconds": round(judge_seconds, 3) if judge_seconds else None,
        "correction_seconds": round(correction_seconds, 3) if correction_seconds else None,
        "diffusion_seconds": round(diffusion_seconds, 3) if diffusion_seconds else None,
        "vlm_seconds": round(vlm_seconds, 3) if vlm_seconds else None,
        "total_seconds": round(total_seconds, 3),
    }
    pipeline_result["timings"] = timings

    experiment_paths = None
    question_page_html = render_question_page_html(
        pipeline_result,
        inputs=run_inputs,
        title=exp_cfg.get("question_page_title", "Matematik Soru Sayfası"),
    )
    if bool(exp_cfg.get("enabled", True)):
        experiment_paths = save_experiment(
            result=pipeline_result,
            config=runtime_config,
            inputs=run_inputs,
            timings=timings,
            output_dir=exp_cfg.get("output_dir", "./experiments"),
        )
        question_page_html = experiment_paths.get("question_page_html", question_page_html)

    # ------------------------------------------------------------
    # OUTPUT
    # ------------------------------------------------------------

    st.success("Sistem çalıştı.")

    tab_output, tab_download, tab_visual, tab_judge, tab_correction, tab_rag, tab_meta, tab_prompt = st.tabs(
        [
            "Üretilen Sorular",
            "İndirme / Deney",
            "Görsel",
            "LLM Judge",
            "Soru Düzeltici",
            "RAG/RAPTOR Chunk'ları",
            "Meta Bilgiler",
            "Prompt / İstek",
        ]
    )

    with tab_output:
        st.subheader(f"{generator_label} Soru Üretici Çıktısı")
        st.text_area(
            "Son Soru Çıktısı",
            value=generated_questions,
            height=650,
            help="Soru düzeltici açıksa burada düzeltilmiş nihai soru metni gösterilir.",
        )
        if correction_result is not None:
            with st.expander("Soru düzeltici öncesi ham çıktı", expanded=False):
                st.text_area(
                    "Ham soru üretici çıktısı",
                    value=original_generated_questions,
                    height=420,
                    key="raw_generated_questions_area",
                )

        question_records = parse_question_records(generated_questions, visual_items)
        st.caption(f"Parser tarafından {len(question_records)} soru kaydı çıkarıldı.")

    with tab_download:
        st.subheader("Soru Sayfası ve Deney Çıktıları")

        st.download_button(
            "Soru sayfasını HTML indir",
            data=question_page_html.encode("utf-8"),
            file_name="soru_sayfasi.html",
            mime="text/html",
            help="Görseller varsa HTML içine gömülü gelir. Tarayıcıdan yazdırarak PDF alınabilir.",
        )

        if experiment_paths:
            st.success(f"Experiment kaydedildi: {experiment_paths['experiment_dir']}")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button(
                    "experiment.json indir",
                    data=Path(experiment_paths["json_path"]).read_bytes(),
                    file_name="experiment.json",
                    mime="application/json",
                )
            with c2:
                st.download_button(
                    "summary.csv indir",
                    data=Path(experiment_paths["summary_csv_path"]).read_bytes(),
                    file_name="summary.csv",
                    mime="text/csv",
                )
            with c3:
                st.download_button(
                    "questions.csv indir",
                    data=Path(experiment_paths["questions_csv_path"]).read_bytes(),
                    file_name="questions.csv",
                    mime="text/csv",
                )

            zip_bytes = zip_directory_bytes(experiment_paths["experiment_dir"])
            st.download_button(
                "Tüm deney klasörünü ZIP indir",
                data=zip_bytes,
                file_name=f"{experiment_paths['experiment_id']}.zip",
                mime="application/zip",
            )
        else:
            st.info("Experiment logging config.yaml içinde kapalı. Sadece HTML soru sayfası indirilebilir.")

    with tab_visual:
        st.subheader("Görsel İçerikli Sorular ve Diffusion Çıktıları")

        c1, c2, c3 = st.columns(3)
        c1.metric("İstenen Görsel Soru", int(visual_question_count))
        c2.metric("Bulunan Görsel Prompt", len(visual_items))
        c3.metric("Üretilen Görsel", len(image_paths))

        if not visual_items:
            st.warning(
                "Model çıktısında `Görsel Promptu:` alanı bulunamadı. "
                "Görsel soru sayısı 0 ise bu normaldir; değilse generator promptunu kontrol et."
            )
        else:
            for item in visual_items:
                q_no = item.get("question_number", "?")
                with st.expander(f"Soru {q_no} görsel promptu", expanded=True):
                    st.markdown("**Görsel Promptu**")
                    st.text(item.get("prompt", ""))

                    images = item.get("images") or []
                    if images:
                        st.success(f"{len(images)} görsel üretildi.")
                        for image_record in images:
                            caption = (
                                f"Soru {q_no} | {image_record.get('backend')} | "
                                f"{image_record.get('model') or ''}"
                            )
                            st.image(image_record.get("image_path"), caption=caption)
                            if image_record.get("code_path"):
                                st.caption(f"Üretilen kod: {image_record.get('code_path')}")
                            if image_record.get("vlm_result") is not None:
                                st.markdown(f"**VLM Judge - {image_record.get('backend')}**")
                                st.json(image_record["vlm_result"])
                    elif item.get("image_path"):
                        st.success(f"Görsel üretildi: {item['image_path']}")
                        st.image(item["image_path"], caption=f"Soru {q_no} görseli")
                        if item.get("vlm_result") is not None:
                            st.markdown("**VLM Judge**")
                            st.json(item["vlm_result"])
                    else:
                        st.info("Bu prompt için henüz gerçek görsel üretilmedi.")

            if diffusion_seconds is not None:
                st.metric("Toplam Görsel Üretim Süresi", f"{diffusion_seconds:.2f} sn")

    with tab_judge:
        st.subheader("LLM Judge Sonucu")

        if judge_result is None:
            st.warning("Judge kapalı veya çalıştırılmadı.")
        else:
            score = judge_result.get("score", None)
            accepted = judge_result.get("accepted", None)

            c1, c2, c3 = st.columns(3)
            c1.metric("Judge Score", score if score is not None else "-")
            c2.metric("Accepted", str(accepted))
            c3.metric("Judge Süresi", f"{judge_seconds:.2f} sn" if judge_seconds else "-")

            st.json(judge_result)

            metrics = judge_result.get("metrics", {}) if isinstance(judge_result, dict) else {}
            if metrics:
                metric_rows = []
                for metric_name, metric in metrics.items():
                    metric_rows.append({
                        "Metrik": metric_name,
                        "Skor": metric.get("score") if isinstance(metric, dict) else metric,
                        "Ağırlık": metric.get("weight") if isinstance(metric, dict) else None,
                        "Gerekçe": metric.get("reason") if isinstance(metric, dict) else "",
                    })
                st.markdown("**Ağırlıklı Judge Metrikleri**")
                st.dataframe(metric_rows, use_container_width=True)

                st.markdown("**CSV'ye Yazılacak Judge Özeti**")
                st.json(flatten_judge_for_csv(judge_result))

    with tab_correction:
        st.subheader("Soru Metni Düzeltici Sonucu")
        if correction_result is None:
            st.info("Soru düzeltici kapalı veya çalıştırılmadı.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Provider", str(correction_result.get("provider", "-")))
            c2.metric("Model", str(correction_result.get("model", "-")))
            c3.metric("Süre", f"{correction_seconds:.2f} sn" if correction_seconds else "-")
            st.markdown("**Özet**")
            st.write(correction_result.get("summary", ""))
            changes = correction_result.get("changes")
            if changes:
                st.markdown("**Yapılan Düzeltmeler**")
                st.json(changes)
            st.markdown("**Düzeltici ham çıktısı**")
            st.json({k: v for k, v in correction_result.items() if k not in {"corrected_questions", "original_questions"}})

    with tab_rag:
        st.subheader("RAG/RAPTOR ile Çekilen 5 Chunk")

        st.markdown(f"**RAG Query:** `{rag_query}`")
        st.markdown(f"**Top K:** `{rag_cfg.get('top_k', 5)}`")
        st.markdown(f"**Retrieval Süresi:** `{rag_seconds:.2f} sn`")

        for doc in retrieved_docs:
            rank = doc.get("rank")
            score = doc.get("score", 0)
            filename = doc.get("filename", "")
            source_path = doc.get("source_path", "")
            chunk_index = doc.get("chunk_index", "")

            with st.expander(
                f"Chunk {rank} | skor={score:.4f} | dosya={filename} | chunk_index={chunk_index}",
                expanded=(rank == 1),
            ):
                st.markdown("**Dosya:**")
                st.code(source_path)

                st.markdown("**Metin:**")
                st.text(doc.get("text", ""))

    with tab_meta:
        st.subheader("Çalışma Meta Bilgileri")

        meta = {
            "base_model_dir": paths["base_model_dir"],
            "adapter_dir": paths["adapter_dir"],
            "faiss_dir": paths["faiss_dir"],
            "embedding_model": rag_cfg["embedding_model"],
            "rag_top_k": rag_cfg.get("top_k", 5),
            "chunk_size": rag_cfg.get("chunk_size"),
            "chunk_overlap": rag_cfg.get("chunk_overlap"),
            "generator_backend": runtime_config.get("generator", {}).get("backend", "local_peft"),
            "generator_model": run_inputs.get("generator_model"),
            "load_in_4bit": runtime_config.get("generator", {}).get("load_in_4bit", gen_cfg.get("load_in_4bit", True)),
            "attn_implementation": gen_cfg.get("attn_implementation", "eager"),
            "max_new_tokens": gen_cfg.get("max_new_tokens"),
            "temperature": gen_cfg.get("temperature"),
            "top_p": gen_cfg.get("top_p"),
            "repetition_penalty": gen_cfg.get("repetition_penalty"),
            "judge_enabled": judge_cfg.get("enabled", False),
            "judge_provider": judge_cfg.get("provider", "gemini"),
            "judge_model": judge_model_ui,
            "question_corrector_enabled": question_corrector_cfg.get("enabled", False),
            "question_corrector_provider": question_corrector_cfg.get("provider", "openrouter"),
            "question_corrector_model": run_inputs.get("question_corrector_model"),
            "vlm_judge_provider": vlm_cfg.get("provider", "gemini"),
            "vlm_judge_model": vlm_model_ui,
            "diffusion_enabled": diffusion_cfg.get("enabled", False),
            "diffusion_selected_backends": diffusion_cfg.get("selected_backends", []),
            "diffusion_openrouter_model": diffusion_cfg.get("openrouter", {}).get("model"),
            "diffusion_openrouter_code_model": diffusion_cfg.get("openrouter_code", {}).get("model"),
            "diffusion_local_model_dir": diffusion_cfg.get("local", {}).get("model_dir"),
            "visual_question_count_requested": int(visual_question_count),
            "visual_prompt_count_found": len(visual_items),
            "image_paths": image_paths,
            "vlm_results": vlm_results,
            "time_rag_seconds": round(rag_seconds, 3),
            "time_generation_seconds": round(gen_seconds, 3),
            "time_judge_seconds": round(judge_seconds, 3) if judge_seconds else None,
            "time_correction_seconds": round(correction_seconds, 3) if correction_seconds else None,
            "time_diffusion_seconds": round(diffusion_seconds, 3) if diffusion_seconds else None,
            "time_vlm_seconds": round(vlm_seconds, 3) if vlm_seconds else None,
            "time_total_seconds": round(total_seconds, 3),
            "experiment_paths": experiment_paths,
        }

        st.json(meta)

    with tab_prompt:
        st.subheader("Kullanıcı İsteği")
        st.text_area("User Request", value=user_request, height=250)

        st.subheader("RAG Context")
        st.text_area("RAG Context", value=rag_context, height=500)

        st.subheader("Modelin Ürettiği Görsel Promptları")
        st.text_area(
            "Görsel Promptları",
            value="\n\n".join([f"Soru {item.get('question_number')}: {item.get('prompt')}" for item in visual_items]),
            height=350,
        )

        st.subheader("Aktif System Prompt")
        active_generator_backend = runtime_config.get("generator", {}).get("backend", "local_peft")
        if active_generator_backend == "openrouter":
            active_system_prompt = runtime_config.get("generator", {}).get("openrouter", {}).get(
                "system_prompt",
                runtime_config.get("generator", {}).get("openrouter_system_prompt", runtime_config.get("generator", {}).get("system_prompt", "")),
            )
        else:
            active_system_prompt = runtime_config.get("generator", {}).get("local", {}).get(
                "system_prompt",
                runtime_config.get("generator", {}).get("local_system_prompt", runtime_config.get("generator", {}).get("system_prompt", "")),
            )
        st.text_area("Seçilen soru üreticiye gönderilen System Prompt", value=active_system_prompt, height=500)

        st.subheader("Soru Düzeltici System Prompt")
        st.text_area(
            "Soru düzelticiye gönderilen System Prompt",
            value=runtime_config.get("question_corrector", {}).get("system_prompt", ""),
            height=360,
        )


if __name__ == "__main__":
    main()