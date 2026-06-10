from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from src.diffusion import build_backend_filename


def clamp_visual_question_count(question_count: int, visual_question_count: int) -> int:
    """Görsel soru sayısını toplam soru sayısına göre güvenli aralığa alır."""
    question_count = max(0, int(question_count))
    visual_question_count = max(0, int(visual_question_count))
    return min(question_count, visual_question_count)


def build_visual_filename(template: str, question_number: int, index: int) -> str:
    """Config'teki dosya adı şablonunu güvenli şekilde doldurur."""
    template = template or "math_visual_q{question_number}.png"
    try:
        return template.format(question_number=question_number, index=index)
    except Exception:
        stem = template.rsplit(".", 1)[0] if "." in template else template
        suffix = "." + template.rsplit(".", 1)[1] if "." in template else ".png"
        return f"{stem}_q{question_number}{suffix}"


def _clean_visual_prompt(raw_prompt: str) -> str:
    prompt = raw_prompt.strip()
    prompt = re.sub(r"^[-•\s]+", "", prompt)
    prompt = prompt.strip().strip('"').strip("'").strip()
    return prompt


def extract_visual_prompts(generated_questions: str) -> List[Dict[str, Any]]:
    """Model çıktısındaki görsel içerikli soruları ve görsel promptlarını çıkarır.

    Beklenen format örneği:

    Soru 1:
    Görsel: Evet
    Görsel Promptu: ...
    Soru Metni: ...

    Model küçük format sapmaları yaparsa da `Görsel Promptu:` alanlarını yakalamaya çalışır.
    """
    text = generated_questions or ""
    visual_items: List[Dict[str, Any]] = []

    block_pattern = re.compile(
        r"(?ms)^\s*Soru\s+(\d+)\s*[:.]\s*(.*?)(?=^\s*Soru\s+\d+\s*[:.]|\Z)"
    )
    prompt_pattern = re.compile(
        r"(?ims)^\s*Görsel\s+Promptu\s*:\s*(.*?)"
        r"(?=^\s*(?:Soru\s+Metni|A\)|B\)|C\)|D\)|E\)|Doğru\s+Cevap|Çözüm|Zorluk\s+Gerekçesi|Görsel\s*:|Soru\s+\d+\s*[:.])|\Z)"
    )
    visual_flag_pattern = re.compile(
        r"(?im)^\s*Görsel(?:\s+(?:Kullanımı|İçerik|İçerikli))?\s*:\s*(evet|var|hayır|yok|hayir)\b"
    )

    for match in block_pattern.finditer(text):
        question_number = int(match.group(1))
        block = match.group(0).strip()
        body = match.group(2)

        prompt_match = prompt_pattern.search(body)
        prompt = _clean_visual_prompt(prompt_match.group(1)) if prompt_match else ""

        flag_match = visual_flag_pattern.search(body)
        flag_value = flag_match.group(1).lower() if flag_match else ""
        is_visual = flag_value in {"evet", "var"} or bool(prompt and prompt.lower() not in {"yok", "hayır", "hayir"})

        if is_visual and prompt and prompt.lower() not in {"yok", "hayır", "hayir"}:
            visual_items.append(
                {
                    "question_number": question_number,
                    "question_text": block,
                    "prompt": prompt,
                    "image_path": None,
                    "vlm_result": None,
                }
            )

    if visual_items:
        return visual_items

    # Fallback: Soru blokları düzgün ayrılmadıysa sadece Görsel Promptu alanlarını yakala.
    fallback_pattern = re.compile(
        r"(?ims)Görsel\s+Promptu\s*:\s*(.*?)(?=\n\s*(?:Soru\s+\d+\s*[:.]|Soru\s+Metni|A\)|Doğru\s+Cevap|Çözüm|Zorluk\s+Gerekçesi)|\Z)"
    )
    for index, match in enumerate(fallback_pattern.finditer(text), start=1):
        prompt = _clean_visual_prompt(match.group(1))
        if prompt and prompt.lower() not in {"yok", "hayır", "hayir"}:
            visual_items.append(
                {
                    "question_number": index,
                    "question_text": "",
                    "prompt": prompt,
                    "image_path": None,
                    "vlm_result": None,
                }
            )

    return visual_items


class QuestionPipeline:
    def __init__(
        self,
        retriever,
        generator,
        llm_judge=None,
        diffusion_generator=None,
        diffusion_generators=None,
        vlm_judge=None,
        question_corrector=None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.llm_judge = llm_judge
        self.diffusion_generator = diffusion_generator
        if diffusion_generators is not None:
            self.diffusion_generators = dict(diffusion_generators)
        elif diffusion_generator is not None:
            self.diffusion_generators = {"default": diffusion_generator}
        else:
            self.diffusion_generators = {}
        self.vlm_judge = vlm_judge
        self.question_corrector = question_corrector
        self.config = config or {}

    def build_user_request(
        self,
        lesson: str,
        grade: str,
        topic: str,
        subtopic: str,
        difficulty: str,
        question_count: int,
        choice_count: int,
        visual_question_count: Optional[int] = None,
    ) -> str:
        visual_cfg = self.config.get("visual_questions", {})
        if visual_question_count is None:
            visual_question_count = int(visual_cfg.get("default_count", 0))
        visual_question_count = clamp_visual_question_count(question_count, visual_question_count)
        force_first_n = bool(visual_cfg.get("force_first_n", True))

        if visual_question_count > 0:
            placement_rule = (
                f"İlk {visual_question_count} soru kesinlikle görsel içerikli olsun; kalan "
                "sorular kesinlikle görselsiz olsun."
                if force_first_n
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

    def run(
        self,
        lesson: str,
        grade: str,
        topic: str,
        subtopic: str,
        difficulty: str,
        question_count: int,
        choice_count: int,
        visual_question_count: Optional[int] = None,
        generate_visual: bool = False,
    ) -> Dict[str, Any]:
        total_start = time.time()
        visual_cfg = self.config.get("visual_questions", {})
        diffusion_cfg = self.config.get("diffusion", {})
        timings: Dict[str, Any] = {
            "rag_seconds": None,
            "generation_seconds": None,
            "judge_seconds": None,
            "diffusion_seconds": None,
            "vlm_seconds": None,
            "correction_seconds": None,
            "total_seconds": None,
        }

        if visual_question_count is None:
            visual_question_count = int(visual_cfg.get("default_count", 0))
        visual_question_count = clamp_visual_question_count(question_count, visual_question_count)

        user_request = self.build_user_request(
            lesson=lesson,
            grade=grade,
            topic=topic,
            subtopic=subtopic,
            difficulty=difficulty,
            question_count=question_count,
            choice_count=choice_count,
            visual_question_count=visual_question_count,
        )

        rag_query = f"{lesson} {grade}. sınıf {topic} {subtopic} {difficulty}"
        rag_start = time.time()
        retrieved_docs = self.retriever.retrieve(rag_query)
        timings["rag_seconds"] = round(time.time() - rag_start, 3)

        rag_context = "\n\n".join(
            [
                f"[Kaynak {i+1}]\n{doc.get('text', '')}"
                for i, doc in enumerate(retrieved_docs)
            ]
        )

        gen_start = time.time()
        generated_questions = self.generator.generate(
            user_request=user_request,
            rag_context=rag_context,
        )
        timings["generation_seconds"] = round(time.time() - gen_start, 3)

        original_generated_questions = generated_questions

        judge_result = None
        if self.llm_judge is not None:
            judge_start = time.time()
            judge_result = self.llm_judge.judge(
                user_request=user_request,
                rag_context=rag_context,
                generated_questions=generated_questions,
            )
            timings["judge_seconds"] = round(time.time() - judge_start, 3)

        correction_result = None
        if self.question_corrector is not None:
            correction_start = time.time()
            correction_result = self.question_corrector.correct(
                user_request=user_request,
                rag_context=rag_context,
                generated_questions=generated_questions,
                judge_result=judge_result,
            )
            corrected_questions = str(correction_result.get("corrected_questions") or "").strip()
            if corrected_questions:
                generated_questions = corrected_questions
            timings["correction_seconds"] = round(time.time() - correction_start, 3)

        visual_items = extract_visual_prompts(generated_questions)

        vlm_results: List[Dict[str, Any]] = []
        filename_template = diffusion_cfg.get("filename_template") or diffusion_cfg.get(
            "filename", "math_visual_q{question_number}.png"
        )

        if generate_visual and self.diffusion_generators and visual_items:
            diffusion_start = time.time()
            generation_kwargs = dict(diffusion_cfg.get("generation_kwargs", {}))
            multi_backend = len(self.diffusion_generators) > 1

            for index, item in enumerate(visual_items, start=1):
                item.setdefault("images", [])
                base_filename = build_visual_filename(
                    template=filename_template,
                    question_number=int(item.get("question_number") or index),
                    index=index,
                )
                for backend_name, diffusion_generator in self.diffusion_generators.items():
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

            timings["diffusion_seconds"] = round(time.time() - diffusion_start, 3)

            if self.vlm_judge is not None:
                vlm_start = time.time()
                for item in visual_items:
                    for image_record in item.get("images", []):
                        image_path = image_record.get("image_path")
                        if not image_path:
                            continue
                        vlm_result = self.vlm_judge.judge_image(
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
                timings["vlm_seconds"] = round(time.time() - vlm_start, 3)

        image_paths = [
            image.get("image_path")
            for item in visual_items
            for image in item.get("images", [])
            if image.get("image_path")
        ]
        if not image_paths:
            image_paths = [item.get("image_path") for item in visual_items if item.get("image_path")]
        timings["total_seconds"] = round(time.time() - total_start, 3)

        return {
            "user_request": user_request,
            "rag_context": rag_context,
            "retrieved_docs": retrieved_docs,
            "generated_questions": generated_questions,
            "original_generated_questions": original_generated_questions,
            "correction_result": correction_result,
            "judge_result": judge_result,
            "visual_question_count": visual_question_count,
            "visual_items": visual_items,
            "diffusion_prompts": [item["prompt"] for item in visual_items],
            "image_paths": image_paths,
            "image_path": image_paths[0] if image_paths else None,
            "vlm_results": vlm_results,
            "vlm_result": vlm_results[0] if vlm_results else None,
            "timings": timings,
        }
