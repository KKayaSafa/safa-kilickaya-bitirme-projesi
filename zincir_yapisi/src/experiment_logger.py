from __future__ import annotations

import base64
import csv
import html
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


QUESTION_BLOCK_RE = re.compile(
    r"(?ms)^\s*Soru\s+(\d+)\s*[:.]\s*(.*?)(?=^\s*Soru\s+\d+\s*[:.]|\Z)"
)

FIELD_START_RE = re.compile(
    r"(?im)^\s*(Görsel|Gorsel|Görsel\s+Promptu|Gorsel\s+Promptu|Soru\s+Metni|Doğru\s+Cevap|Dogru\s+Cevap|Çözüm|Cozum|Zorluk\s+Gerekçesi|Zorluk\s+Gerekcesi)\s*:"
)

OPTION_RE = re.compile(
    r"(?m)^\s*([A-E])\s*[\).:]\s*(.+?)(?=\n\s*[A-E]\s*[\).:]|\n\s*Doğru\s+Cevap\s*:|\n\s*Dogru\s+Cevap\s*:|\Z)",
    re.DOTALL,
)


DEFAULT_JUDGE_METRICS = {
    "mathematical_correctness": 0.30,
    "format_compliance": 0.15,
    "curriculum_alignment": 0.15,
    "difficulty_appropriateness": 0.10,
    "visual_requirement_compliance": 0.15,
    "solution_quality": 0.10,
    "language_clarity": 0.05,
}

METRIC_LABELS_TR = {
    "mathematical_correctness": "Matematiksel doğruluk",
    "format_compliance": "Soru formatı",
    "curriculum_alignment": "Konu/kazanım uyumu",
    "difficulty_appropriateness": "Zorluk uygunluğu",
    "visual_requirement_compliance": "Görsel soru/prompt uyumu",
    "solution_quality": "Çözüm kalitesi",
    "language_clarity": "Dil ve anlatım",
}


def now_experiment_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    try:
        return str(value)
    except Exception:
        return None


def _strip_field_name(text: str, field_names: Iterable[str]) -> str:
    names = "|".join(re.escape(x) for x in field_names)
    return re.sub(rf"(?is)^\s*(?:{names})\s*:\s*", "", text or "").strip()


def _extract_field(block: str, start_names: Iterable[str], end_names: Optional[Iterable[str]] = None) -> str:
    start_pattern = "|".join(re.escape(x) for x in start_names)
    if end_names is None:
        end_pattern = r"Görsel|Gorsel|Görsel\s+Promptu|Gorsel\s+Promptu|Soru\s+Metni|Doğru\s+Cevap|Dogru\s+Cevap|Çözüm|Cozum|Zorluk\s+Gerekçesi|Zorluk\s+Gerekcesi"
    else:
        end_names = list(end_names)
        end_pattern = "|".join(re.escape(x) for x in end_names)

    if end_pattern:
        pattern_text = rf"(?ims)^\s*(?:{start_pattern})\s*:\s*(.*?)(?=^\s*(?:{end_pattern})\s*:|\Z)"
    else:
        pattern_text = rf"(?ims)^\s*(?:{start_pattern})\s*:\s*(.*?)\Z"
    pattern = re.compile(pattern_text)
    match = pattern.search(block or "")
    return match.group(1).strip() if match else ""


def _extract_question_text(block: str) -> str:
    text = _extract_field(
        block,
        ["Soru Metni"],
        ["Doğru Cevap", "Dogru Cevap", "Çözüm", "Cozum", "Zorluk Gerekçesi", "Zorluk Gerekcesi"],
    )
    # Soru metninden seçenekleri ayır.
    text = re.split(r"(?m)^\s*A\s*[\).:]\s*", text, maxsplit=1)[0].strip()
    return text


def _clean_option_value(value: str) -> str:
    value = re.sub(r"\s+", " ", (value or "").strip())
    # HTML tarafında <ol type="A"> zaten A., B. etiketini otomatik basar.
    # Model bazen değer içinde de A), A. veya A.A) gibi etiket bırakırsa temizle.
    for _ in range(3):
        new_value = re.sub(r"^\s*[A-E]\s*[\).:]\s*", "", value).strip()
        if new_value == value:
            break
        value = new_value
    return value


def _extract_options(block: str) -> Dict[str, str]:
    options: Dict[str, str] = {}
    for match in OPTION_RE.finditer(block or ""):
        label = match.group(1).strip()
        value = _clean_option_value(match.group(2))
        options[label] = value
    return options


def _truthy_visual(value: str) -> bool:
    normalized = (value or "").strip().lower()
    return normalized in {"evet", "var", "true", "1", "gerekli"}


def _visual_image_records(visual_item: Dict[str, Any]) -> List[Dict[str, Any]]:
    images = visual_item.get("images") if isinstance(visual_item, dict) else None
    records: List[Dict[str, Any]] = []
    if isinstance(images, list):
        for image in images:
            if isinstance(image, dict) and image.get("image_path"):
                records.append(image)
    if not records and isinstance(visual_item, dict) and visual_item.get("image_path"):
        records.append({
            "backend": visual_item.get("backend") or "default",
            "model": visual_item.get("model"),
            "image_path": visual_item.get("image_path"),
            "vlm_result": visual_item.get("vlm_result"),
        })
    return records


def _join_paths(paths: Iterable[Any]) -> str:
    return " | ".join(str(path) for path in paths if path)


def parse_question_records(
    generated_questions: str,
    visual_items: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Model çıktısını soru bazlı tabloya çevirmeye çalışır.

    Bu fonksiyon katı bir parser değil; model küçük format sapmaları yaptığında bile
    soru sayfası ve deney CSV'si üretilebilsin diye toleranslı çalışır.
    """
    visual_items = visual_items or []
    visuals_by_no = {
        safe_int(item.get("question_number"), idx): item
        for idx, item in enumerate(visual_items, start=1)
    }

    records: List[Dict[str, Any]] = []
    text = generated_questions or ""

    for match in QUESTION_BLOCK_RE.finditer(text):
        q_no = safe_int(match.group(1), len(records) + 1)
        block = match.group(0).strip()
        body = match.group(2).strip()
        visual_value = _extract_field(body, ["Görsel", "Gorsel"], ["Görsel Promptu", "Gorsel Promptu", "Soru Metni"])
        visual_prompt = _extract_field(body, ["Görsel Promptu", "Gorsel Promptu"], ["Soru Metni", "Doğru Cevap", "Dogru Cevap", "Çözüm", "Cozum", "Zorluk Gerekçesi", "Zorluk Gerekcesi"])
        if not visual_prompt and q_no in visuals_by_no:
            visual_prompt = str(visuals_by_no[q_no].get("prompt") or "")

        is_visual = _truthy_visual(visual_value) or bool(
            visual_prompt and visual_prompt.strip().lower() not in {"yok", "hayır", "hayir", "none"}
        )
        visual_item = visuals_by_no.get(q_no, {})
        options = _extract_options(block)

        record = {
            "question_number": q_no,
            "is_visual": is_visual,
            "visual_label": visual_value.strip(),
            "visual_prompt": visual_prompt.strip(),
            "question_text": _extract_question_text(body),
            "options": options,
            "correct_answer": _extract_field(body, ["Doğru Cevap", "Dogru Cevap"], ["Çözüm", "Cozum", "Zorluk Gerekçesi", "Zorluk Gerekcesi"]),
            "solution": _extract_field(body, ["Çözüm", "Cozum"], ["Zorluk Gerekçesi", "Zorluk Gerekcesi"]),
            "difficulty_reason": _extract_field(body, ["Zorluk Gerekçesi", "Zorluk Gerekcesi"], []),
            "image_path": visual_item.get("image_path"),
            "image_records": _visual_image_records(visual_item),
            "image_paths": [img.get("image_path") for img in _visual_image_records(visual_item)],
            "vlm_result": visual_item.get("vlm_result"),
            "vlm_results": [img.get("vlm_result") for img in _visual_image_records(visual_item) if img.get("vlm_result")],
            "raw_block": block,
        }
        records.append(record)

    if records:
        return records

    # Fallback: Soru blokları yakalanamadıysa tüm çıktıyı tek kayıt olarak sakla.
    return [
        {
            "question_number": 1,
            "is_visual": bool(visual_items),
            "visual_label": "",
            "visual_prompt": visual_items[0].get("prompt", "") if visual_items else "",
            "question_text": text.strip(),
            "options": {},
            "correct_answer": "",
            "solution": "",
            "difficulty_reason": "",
            "image_path": visual_items[0].get("image_path") if visual_items else None,
            "image_records": _visual_image_records(visual_items[0]) if visual_items else [],
            "image_paths": [img.get("image_path") for img in _visual_image_records(visual_items[0])] if visual_items else [],
            "vlm_result": visual_items[0].get("vlm_result") if visual_items else None,
            "vlm_results": [img.get("vlm_result") for img in _visual_image_records(visual_items[0]) if img.get("vlm_result")] if visual_items else [],
            "raw_block": text.strip(),
        }
    ]


def _image_to_data_uri(path_value: Any) -> Optional[str]:
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.exists() or not path.is_file():
        return None
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{data}"


def render_question_page_html(
    result: Dict[str, Any],
    inputs: Optional[Dict[str, Any]] = None,
    title: str = "Matematik Soru Sayfası",
) -> str:
    inputs = inputs or {}
    question_records = parse_question_records(
        result.get("generated_questions", ""),
        result.get("visual_items", []),
    )

    meta_bits = []
    for label, key in [
        ("Ders", "lesson"),
        ("Sınıf", "grade"),
        ("Konu", "topic"),
        ("Alt konu", "subtopic"),
        ("Zorluk", "difficulty"),
        ("Soru sayısı", "question_count"),
        ("Görsel soru", "visual_question_count"),
    ]:
        if inputs.get(key) not in (None, ""):
            meta_bits.append(f"<span><strong>{html.escape(label)}:</strong> {html.escape(str(inputs[key]))}</span>")

    question_html_parts: List[str] = []
    for record in question_records:
        q_no = record.get("question_number")
        options = record.get("options") or {}
        option_html = "".join(
            f"<li>{html.escape(_clean_option_value(str(value)))}</li>"
            for _label, value in options.items()
        )
        image_html_parts: List[str] = []
        image_records = record.get("image_records") or []
        if not image_records and record.get("image_path"):
            image_records = [{"backend": "default", "image_path": record.get("image_path")}]
        for image_record in image_records:
            image_uri = _image_to_data_uri(image_record.get("image_path"))
            if not image_uri:
                continue
            backend = html.escape(str(image_record.get("backend") or "görsel"))
            model = html.escape(str(image_record.get("model") or ""))
            caption = f"Soru {html.escape(str(q_no))} görseli - {backend}" + (f" - {model}" if model else "")
            image_html_parts.append(
                '<figure class="visual">'
                f'<img src="{image_uri}" alt="{caption}" />'
                f'<figcaption>{caption}</figcaption>'
                '</figure>'
            )
        image_html = "".join(image_html_parts)
        if not image_html and record.get("is_visual"):
            image_html = '<div class="visual-placeholder">Bu soru görsel içeriklidir; ancak gerçek görsel üretilmemiştir.</div>'

        answer = html.escape(str(record.get("correct_answer") or ""))
        solution = html.escape(str(record.get("solution") or ""))
        visual_badge = "Görsel içerikli" if record.get("is_visual") else "Metin tabanlı"
        question_text = html.escape(str(record.get("question_text") or record.get("raw_block") or ""))

        question_html_parts.append(
            f"""
            <section class="question-card">
              <div class="question-header">
                <h2>Soru {html.escape(str(q_no))}</h2>
                <span class="badge">{html.escape(visual_badge)}</span>
              </div>
              {image_html}
              <div class="question-text">{question_text.replace(chr(10), '<br>')}</div>
              <ol class="options" type="A">{option_html}</ol>
              <details class="answer">
                <summary>Cevap ve çözüm</summary>
                <p><strong>Doğru Cevap:</strong> {answer}</p>
                <p><strong>Çözüm:</strong><br>{solution.replace(chr(10), '<br>')}</p>
              </details>
            </section>
            """
        )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{ font-family: Arial, Helvetica, sans-serif; color: #111827; background: #f3f4f6; }}
    body {{ margin: 0; padding: 32px; }}
    .page {{ max-width: 960px; margin: 0 auto; }}
    .cover {{ background: white; border: 1px solid #e5e7eb; border-radius: 18px; padding: 28px; margin-bottom: 20px; box-shadow: 0 8px 22px rgba(15,23,42,.06); }}
    h1 {{ margin: 0 0 10px; font-size: 28px; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 10px 18px; color: #374151; font-size: 14px; }}
    .question-card {{ break-inside: avoid; background: white; border: 1px solid #e5e7eb; border-radius: 18px; padding: 24px; margin: 20px 0; box-shadow: 0 8px 22px rgba(15,23,42,.06); }}
    .question-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid #e5e7eb; padding-bottom: 10px; margin-bottom: 16px; }}
    .question-header h2 {{ margin: 0; font-size: 21px; }}
    .badge {{ background: #eef2ff; color: #3730a3; padding: 6px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .question-text {{ font-size: 16px; line-height: 1.6; margin: 14px 0; }}
    .options {{ margin: 12px 0 16px 22px; padding: 0; line-height: 1.7; }}
    .options li {{ margin: 5px 0; }}
    .visual {{ margin: 16px 0; text-align: center; }}
    .visual img {{ max-width: 100%; border: 1px solid #e5e7eb; border-radius: 14px; }}
    .visual figcaption {{ color: #6b7280; font-size: 13px; margin-top: 6px; }}
    .visual-placeholder {{ border: 1px dashed #9ca3af; border-radius: 14px; padding: 18px; color: #6b7280; background: #f9fafb; margin: 14px 0; }}
    details.answer {{ margin-top: 14px; background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 12px; padding: 12px 14px; }}
    details.answer summary {{ cursor: pointer; font-weight: 700; }}
    @media print {{ body {{ background: white; padding: 0; }} .cover, .question-card {{ box-shadow: none; border-color: #d1d5db; }} .question-card {{ page-break-inside: avoid; }} }}
  </style>
</head>
<body>
  <main class="page">
    <section class="cover">
      <h1>{html.escape(title)}</h1>
      <div class="meta">{''.join(meta_bits)}<span><strong>Oluşturma:</strong> {html.escape(generated_at)}</span></div>
    </section>
    {''.join(question_html_parts)}
  </main>
</body>
</html>
"""


def normalize_judge_result(judge_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(judge_result, dict):
        return {}
    normalized = dict(judge_result)
    metrics = normalized.get("metrics") if isinstance(normalized.get("metrics"), dict) else {}
    # Eski judge cevaplarında score tek değer olarak gelir. final_score yoksa score'u kullan.
    if "final_score" not in normalized:
        normalized["final_score"] = normalized.get("score")
    if "score" not in normalized:
        normalized["score"] = normalized.get("final_score")
    normalized["metrics"] = metrics
    return normalized


def flatten_judge_for_csv(judge_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    judge = normalize_judge_result(judge_result)
    flat: Dict[str, Any] = {
        "judge_score": judge.get("score"),
        "judge_final_score": judge.get("final_score"),
        "judge_accepted": judge.get("accepted"),
        "judge_summary": judge.get("summary"),
        "judge_provider": judge.get("provider"),
        "judge_model": judge.get("model"),
    }
    metrics = judge.get("metrics") or {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            flat[f"metric_{key}_score"] = value.get("score")
            flat[f"metric_{key}_weight"] = value.get("weight")
            flat[f"metric_{key}_reason"] = value.get("reason")
        else:
            flat[f"metric_{key}_score"] = value
    return flat


def build_summary_row(
    experiment_id: str,
    inputs: Dict[str, Any],
    result: Dict[str, Any],
    timings: Dict[str, Any],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "lesson": inputs.get("lesson"),
        "grade": inputs.get("grade"),
        "topic": inputs.get("topic"),
        "subtopic": inputs.get("subtopic"),
        "difficulty": inputs.get("difficulty"),
        "question_count_requested": inputs.get("question_count"),
        "choice_count": inputs.get("choice_count"),
        "visual_question_count_requested": inputs.get("visual_question_count"),
        "visual_prompt_count_found": len(result.get("visual_items", []) or []),
        "image_count_generated": len(result.get("image_paths", []) or []),
        "generator_provider": inputs.get("generator_provider"),
        "generator_model": inputs.get("generator_model"),
        "selected_image_backends": _join_paths(inputs.get("selected_image_backends", []) or []),
        "judge_provider": inputs.get("judge_provider"),
        "vlm_judge_provider": inputs.get("vlm_judge_provider"),
        "time_rag_seconds": timings.get("rag_seconds"),
        "time_generation_seconds": timings.get("generation_seconds"),
        "time_judge_seconds": timings.get("judge_seconds"),
        "time_diffusion_seconds": timings.get("diffusion_seconds"),
        "time_vlm_seconds": timings.get("vlm_seconds"),
        "time_correction_seconds": timings.get("correction_seconds"),
        "time_total_seconds": timings.get("total_seconds"),
        "question_corrector_provider": inputs.get("question_corrector_provider"),
        "question_corrector_model": inputs.get("question_corrector_model"),
        "question_corrector_changed": (result.get("correction_result") or {}).get("changed") if isinstance(result.get("correction_result"), dict) else None,
        "question_corrector_summary": (result.get("correction_result") or {}).get("summary") if isinstance(result.get("correction_result"), dict) else None,
    }
    row.update(flatten_judge_for_csv(result.get("judge_result")))
    return row


def build_question_rows(
    experiment_id: str,
    result: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    records = parse_question_records(result.get("generated_questions", ""), result.get("visual_items", []))
    for record in records:
        options = record.get("options") or {}
        image_records = record.get("image_records") or []
        row: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "question_number": record.get("question_number"),
            "is_visual": record.get("is_visual"),
            "has_visual_prompt": bool(record.get("visual_prompt") and str(record.get("visual_prompt")).lower() not in {"yok", "hayır", "hayir"}),
            "image_path": record.get("image_path"),
            "image_paths": _join_paths(record.get("image_paths") or []),
            "image_backends": " | ".join(str(img.get("backend")) for img in image_records if img.get("backend")),
            "code_paths": _join_paths(img.get("code_path") for img in image_records if img.get("code_path")),
            "correct_answer": record.get("correct_answer"),
            "question_text": record.get("question_text"),
            "option_A": options.get("A"),
            "option_B": options.get("B"),
            "option_C": options.get("C"),
            "option_D": options.get("D"),
            "option_E": options.get("E"),
            "visual_prompt": record.get("visual_prompt"),
            "difficulty_reason": record.get("difficulty_reason"),
        }
        for image in image_records:
            backend = re.sub(r"[^A-Za-z0-9_]+", "_", str(image.get("backend") or "unknown").strip().lower())
            if not backend:
                backend = "unknown"
            row[f"{backend}_image_path"] = image.get("image_path")
            row[f"{backend}_model"] = image.get("model")
            row[f"{backend}_code_path"] = image.get("code_path")
            row[f"{backend}_language"] = image.get("language")
            vlm = image.get("vlm_result") if isinstance(image.get("vlm_result"), dict) else {}
            row[f"{backend}_vlm_score"] = vlm.get("score")
            row[f"{backend}_vlm_accepted"] = vlm.get("accepted")
            row[f"{backend}_vlm_summary"] = vlm.get("summary")
            row[f"{backend}_vlm_provider"] = vlm.get("provider")
            row[f"{backend}_vlm_model"] = vlm.get("model")
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _copy_images_to_experiment(image_paths: Iterable[Any], experiment_dir: Path) -> List[str]:
    copied: List[str] = []
    image_dir = experiment_dir / "images"
    for image_path in image_paths:
        if not image_path:
            continue
        src = Path(str(image_path))
        if not src.exists() or not src.is_file():
            continue
        image_dir.mkdir(parents=True, exist_ok=True)
        target = image_dir / src.name
        if target.exists():
            target = image_dir / f"{target.stem}_{len(copied)+1}{target.suffix}"
        shutil.copy2(src, target)
        copied.append(str(target))
    return copied


def _collect_code_paths(result: Dict[str, Any]) -> List[str]:
    code_paths: List[str] = []
    for item in result.get("visual_items", []) or []:
        if not isinstance(item, dict):
            continue
        for image in item.get("images", []) or []:
            if isinstance(image, dict) and image.get("code_path"):
                code_paths.append(str(image.get("code_path")))
    return code_paths


def _copy_code_files_to_experiment(code_paths: Iterable[Any], experiment_dir: Path) -> List[str]:
    copied: List[str] = []
    code_dir = experiment_dir / "codes"
    for code_path in code_paths:
        if not code_path:
            continue
        src = Path(str(code_path))
        if not src.exists() or not src.is_file():
            continue
        code_dir.mkdir(parents=True, exist_ok=True)
        target = code_dir / src.name
        if target.exists():
            target = code_dir / f"{target.stem}_{len(copied)+1}{target.suffix}"
        shutil.copy2(src, target)
        copied.append(str(target))
    return copied


def save_experiment(
    result: Dict[str, Any],
    config: Dict[str, Any],
    inputs: Dict[str, Any],
    timings: Dict[str, Any],
    output_dir: Optional[str] = None,
    experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    exp_cfg = config.get("experiments", {}) if isinstance(config, dict) else {}
    base_dir = Path(output_dir or exp_cfg.get("output_dir", "./experiments"))
    experiment_id = experiment_id or now_experiment_id()
    experiment_dir = base_dir / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)

    copied_images = _copy_images_to_experiment(result.get("image_paths", []) or [], experiment_dir)
    copied_codes = _copy_code_files_to_experiment(_collect_code_paths(result), experiment_dir)
    question_page_html = render_question_page_html(
        result,
        inputs=inputs,
        title=exp_cfg.get("question_page_title", "Matematik Soru Sayfası"),
    )

    summary_row = build_summary_row(experiment_id, inputs, result, timings)
    question_rows = build_question_rows(experiment_id, result)

    payload = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "inputs": inputs,
        "timings": timings,
        "summary": summary_row,
        "questions_table": question_rows,
        "generated_questions": result.get("generated_questions"),
        "original_generated_questions": result.get("original_generated_questions"),
        "correction_result": result.get("correction_result"),
        "user_request": result.get("user_request"),
        "rag_context": result.get("rag_context"),
        "retrieved_docs": result.get("retrieved_docs"),
        "visual_items": result.get("visual_items"),
        "diffusion_prompts": result.get("diffusion_prompts"),
        "image_paths": result.get("image_paths"),
        "copied_image_paths": copied_images,
        "copied_code_paths": copied_codes,
        "judge_result": result.get("judge_result"),
        "vlm_results": result.get("vlm_results"),
        "config_snapshot": {
            "project": config.get("project"),
            "rag": config.get("rag"),
            "generator": {k: v for k, v in (config.get("generator", {}) or {}).items() if k != "system_prompt"},
            "judge": {k: v for k, v in (config.get("judge", {}) or {}).items() if "key" not in k.lower()},
            "question_corrector": {k: v for k, v in (config.get("question_corrector", {}) or {}).items() if "key" not in k.lower()},
            "vlm_judge": {k: v for k, v in (config.get("vlm_judge", {}) or {}).items() if "key" not in k.lower()},
            "visual_questions": config.get("visual_questions"),
            "diffusion": {k: v for k, v in (config.get("diffusion", {}) or {}).items() if k not in {"openrouter"}},
        },
    }

    json_path = experiment_dir / "experiment.json"
    summary_csv_path = experiment_dir / "summary.csv"
    questions_csv_path = experiment_dir / "questions.csv"
    html_path = experiment_dir / "question_page.html"

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    _write_csv(summary_csv_path, [summary_row])
    _write_csv(questions_csv_path, question_rows)
    html_path.write_text(question_page_html, encoding="utf-8")

    return {
        "experiment_id": experiment_id,
        "experiment_dir": str(experiment_dir),
        "json_path": str(json_path),
        "summary_csv_path": str(summary_csv_path),
        "questions_csv_path": str(questions_csv_path),
        "question_page_path": str(html_path),
        "question_page_html": question_page_html,
        "copied_image_paths": copied_images,
        "copied_code_paths": copied_codes,
    }


def zip_directory_bytes(directory: str | Path) -> bytes:
    directory = Path(directory)
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in directory.rglob("*"):
            if path.is_file():
                zf.write(path, arcname=str(path.relative_to(directory.parent)))
    buffer.seek(0)
    return buffer.getvalue()
