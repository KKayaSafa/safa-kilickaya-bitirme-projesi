from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from google import genai


DEFAULT_METRIC_WEIGHTS: Dict[str, float] = {
    "mathematical_correctness": 0.30,
    "format_compliance": 0.15,
    "curriculum_alignment": 0.15,
    "difficulty_appropriateness": 0.10,
    "visual_requirement_compliance": 0.15,
    "solution_quality": 0.10,
    "language_clarity": 0.05,
}

METRIC_DESCRIPTIONS_TR: Dict[str, str] = {
    "mathematical_correctness": "Soru kökü, seçenekler, doğru cevap ve çözüm matematiksel olarak doğru mu? Tek doğru cevap var mı?",
    "format_compliance": "İstenen soru sayısı, şık sayısı, zorunlu alanlar ve çıktı formatı eksiksiz mi?",
    "curriculum_alignment": "Ders, sınıf, konu, alt konu ve RAG bağlamıyla uyumlu mu? Müfredata aykırı veya bağlamla çelişen bilgi var mı?",
    "difficulty_appropriateness": "Kolay/orta/zor seviyesi istenen düzeye uygun mu? Zorluk gerekçesi mantıklı mı?",
    "visual_requirement_compliance": "İstenen sayıda görsel içerikli soru var mı? Görsel promptları üretilebilir, cevabı ele vermeyen ve çözüm için gerekli mi? Görselsiz sorularda Görsel Promptu: Yok yazıyor mu?",
    "solution_quality": "Çözümler kısa, anlaşılır, doğru cevabı destekleyen ve öğrenci seviyesine uygun mu?",
    "language_clarity": "Türkçe anlatım açık, hatasız, yaş düzeyine uygun ve gereksiz açıklamalardan arınmış mı?",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


class BaseLLMJudge:
    """LLM tabanlı soru kalite judge için ortak değerlendirme mantığı."""

    provider_name = "base"

    def __init__(
        self,
        model: str,
        min_accept_score: int = 80,
        metric_weights: Optional[Dict[str, float]] = None,
    ):
        self.model = model
        self.min_accept_score = int(min_accept_score)
        self.metric_weights = self._normalize_weights(metric_weights or DEFAULT_METRIC_WEIGHTS)

    @staticmethod
    def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
        cleaned: Dict[str, float] = {}
        for key, value in weights.items():
            cleaned[key] = max(0.0, _safe_float(value, 0.0))
        total = sum(cleaned.values())
        if total <= 0:
            return dict(DEFAULT_METRIC_WEIGHTS)
        return {key: value / total for key, value in cleaned.items()}

    @staticmethod
    def _strip_json_fence(text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @classmethod
    def _extract_json_object(cls, text: str) -> str:
        """Markdown/prose karışırsa ilk JSON nesnesini yakalamaya çalışır."""
        text = cls._strip_json_fence(text)
        if text.startswith("{") and text.endswith("}"):
            return text
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    def _build_metric_instruction(self) -> str:
        lines = []
        for key, weight in self.metric_weights.items():
            description = METRIC_DESCRIPTIONS_TR.get(key, key)
            lines.append(f'- "{key}" ağırlık={weight:.4f}: {description}')
        return "\n".join(lines)

    def _calculate_final_score(self, data: Dict[str, Any]) -> float:
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        weighted_total = 0.0
        weight_total = 0.0
        for key, default_weight in self.metric_weights.items():
            metric = metrics.get(key, {})
            if isinstance(metric, dict):
                score = metric.get("score", 0)
                weight = metric.get("weight", default_weight)
            else:
                score = metric
                weight = default_weight
            score_f = max(0.0, min(100.0, _safe_float(score, 0.0)))
            weight_f = max(0.0, _safe_float(weight, default_weight))
            weighted_total += score_f * weight_f
            weight_total += weight_f
        if weight_total <= 0:
            return _safe_float(data.get("final_score", data.get("score", 0)), 0.0)
        return round(weighted_total / weight_total, 2)

    def _normalize_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict):
            data = {}

        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        normalized_metrics: Dict[str, Any] = {}
        for key, weight in self.metric_weights.items():
            metric = metrics.get(key, {})
            if isinstance(metric, dict):
                score = metric.get("score", 0)
                reason = metric.get("reason", "")
            else:
                score = metric if metric not in (None, "") else 0
                reason = ""
            score = round(max(0.0, min(100.0, _safe_float(score, 0.0))), 2)
            normalized_metrics[key] = {
                "score": score,
                "weight": round(float(weight), 4),
                "reason": str(reason or ""),
            }

        data["metrics"] = normalized_metrics
        final_score = self._calculate_final_score(data)
        data["final_score"] = final_score
        data["score"] = final_score
        data["accepted"] = bool(data.get("accepted", final_score >= self.min_accept_score))
        data.setdefault("summary", "")
        data.setdefault("major_errors", [])
        data.setdefault("minor_errors", [])
        data.setdefault("fix_suggestions", [])
        data.setdefault("question_level_findings", [])
        data["provider"] = self.provider_name
        data["model"] = self.model
        return data

    def _build_prompt(self, user_request: str, rag_context: str, generated_questions: str) -> str:
        metric_instruction = self._build_metric_instruction()
        return f"""
Sen profesyonel bir matematik ölçme-değerlendirme uzmanı ve soru kalite denetçisisin.
Aşağıdaki üretilen çoktan seçmeli matematik sorularını, istenen parametrelere ve RAG bağlamına göre değerlendir.

KULLANICI İSTEĞİ:
{user_request}

RAG BAĞLAMI:
{rag_context}

ÜRETİLEN SORULAR:
{generated_questions}

Değerlendirme prensipleri:
- Her metrik için 0-100 arası puan ver.
- 100 kusursuz, 80 küçük eksikler dışında iyi, 60 kabul edilebilir ama belirgin sorunlu, 40 ciddi sorunlu, 0 tamamen hatalı anlamına gelir.
- Matematiksel hata, birden fazla doğru şık, yanlış doğru cevap veya çözümde çelişki varsa mathematical_correctness puanını ciddi düşür.
- İstenen soru sayısı/şık sayısı/alan formatı bozuksa format_compliance puanını düşür.
- Görsel içerikli soru sayısı, `Görsel: Evet/Hayır`, `Görsel Promptu` kuralları veya görselin cevabı ele vermeme ilkesi bozulursa visual_requirement_compliance puanını düşür.
- Final skoru ağırlıklı ortalama olarak hesapla.

Metrikler ve ağırlıklar:
{metric_instruction}

Sadece geçerli JSON döndür. Markdown bloğu, açıklama veya kod bloğu kullanma.

JSON şeması:
{{
  "final_score": 0-100,
  "score": 0-100,
  "accepted": true/false,
  "summary": "kısa genel değerlendirme",
  "metrics": {{
    "mathematical_correctness": {{"score": 0-100, "weight": {self.metric_weights.get('mathematical_correctness', 0):.4f}, "reason": "gerekçe"}},
    "format_compliance": {{"score": 0-100, "weight": {self.metric_weights.get('format_compliance', 0):.4f}, "reason": "gerekçe"}},
    "curriculum_alignment": {{"score": 0-100, "weight": {self.metric_weights.get('curriculum_alignment', 0):.4f}, "reason": "gerekçe"}},
    "difficulty_appropriateness": {{"score": 0-100, "weight": {self.metric_weights.get('difficulty_appropriateness', 0):.4f}, "reason": "gerekçe"}},
    "visual_requirement_compliance": {{"score": 0-100, "weight": {self.metric_weights.get('visual_requirement_compliance', 0):.4f}, "reason": "gerekçe"}},
    "solution_quality": {{"score": 0-100, "weight": {self.metric_weights.get('solution_quality', 0):.4f}, "reason": "gerekçe"}},
    "language_clarity": {{"score": 0-100, "weight": {self.metric_weights.get('language_clarity', 0):.4f}, "reason": "gerekçe"}}
  }},
  "question_level_findings": [
    {{"question_number": 1, "score": 0-100, "issues": ["varsa sorun"], "strengths": ["varsa güçlü yön"]}}
  ],
  "major_errors": ["kritik hata listesi"],
  "minor_errors": ["küçük hata listesi"],
  "fix_suggestions": ["iyileştirme önerileri"]
}}
""".strip()

    def _generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def judge(self, user_request: str, rag_context: str, generated_questions: str) -> Dict[str, Any]:
        prompt = self._build_prompt(user_request, rag_context, generated_questions)
        text = self._generate_text(prompt)
        json_text = self._extract_json_object(text)
        try:
            data = json.loads(json_text)
        except Exception:
            data = {
                "score": 0,
                "final_score": 0,
                "accepted": False,
                "summary": f"{self.provider_name} judge JSON formatında cevap döndürmedi.",
                "metrics": {},
                "major_errors": ["Judge cevabı JSON parse edilemedi."],
                "minor_errors": [],
                "fix_suggestions": ["Judge prompt'unu, model seçimini veya provider ayarını kontrol et."],
                "raw_response": text,
            }
        return self._normalize_response(data)


class GeminiLLMJudge(BaseLLMJudge):
    provider_name = "gemini"

    def __init__(
        self,
        api_key_env: str = "GEMINI_API_KEY",
        model: str = "gemini-2.5-flash",
        min_accept_score: int = 80,
        metric_weights: Optional[Dict[str, float]] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="API_KEYIN"'
            )
        super().__init__(model=model, min_accept_score=min_accept_score, metric_weights=metric_weights)
        self.api_key_env = api_key_env
        self.client = genai.Client(api_key=api_key)

    def _generate_text(self, prompt: str) -> str:
        response = self.client.models.generate_content(model=self.model, contents=prompt)
        return (response.text or "").strip()


class OpenRouterLLMJudge(BaseLLMJudge):
    provider_name = "openrouter"

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "google/gemini-3.5-flash",
        min_accept_score: int = 80,
        metric_weights: Optional[Dict[str, float]] = None,
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: int = 180,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Question Judge",
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="OPENROUTER_API_KEYIN"'
            )
        super().__init__(model=model, min_accept_score=min_accept_score, metric_weights=metric_weights)
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout_seconds = int(timeout_seconds)
        self.http_referer = http_referer
        self.app_title = app_title
        self.extra_body = extra_body or {}
        self.last_response: Optional[Dict[str, Any]] = None

    def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.app_title:
            headers["X-Title"] = self.app_title

        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenRouter Judge HTTP {exc.code} hatası: {error_body[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Judge bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter Judge JSON cevabı parse edilemedi: {body[:1000]}") from exc

    @staticmethod
    def _extract_message_content(response: Dict[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(parts)
        return json.dumps(content, ensure_ascii=False)

    def _generate_text(self, prompt: str) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict Turkish mathematics assessment judge. "
                        "Return only valid JSON. Do not use markdown."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "stream": False,
        }
        payload.update(self.extra_body)
        response = self._post_json(payload)
        self.last_response = response
        return self._extract_message_content(response).strip()


def build_llm_judge(config: Dict[str, Any]):
    """config['judge'] içindeki provider'a göre Gemini veya OpenRouter judge oluşturur."""
    judge_cfg = config.get("judge", {}) or {}
    if not judge_cfg.get("enabled", False):
        return None

    provider = str(judge_cfg.get("provider", "gemini")).lower()
    metric_weights = judge_cfg.get("metrics")
    min_accept_score = int(judge_cfg.get("min_accept_score", 80))

    if provider == "gemini":
        gemini_cfg = judge_cfg.get("gemini", {}) or {}
        return GeminiLLMJudge(
            api_key_env=gemini_cfg.get("api_key_env", judge_cfg.get("api_key_env", "GEMINI_API_KEY")),
            model=gemini_cfg.get("model", judge_cfg.get("llm_model", judge_cfg.get("model", "gemini-2.5-flash"))),
            min_accept_score=min_accept_score,
            metric_weights=metric_weights,
        )

    if provider in {"openrouter", "openrouter_api"}:
        openrouter_cfg = judge_cfg.get("openrouter", {}) or {}
        return OpenRouterLLMJudge(
            api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
            model=openrouter_cfg.get("model", judge_cfg.get("llm_model", "google/gemini-3.5-flash")),
            min_accept_score=min_accept_score,
            metric_weights=metric_weights,
            endpoint=openrouter_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
            timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
            http_referer=openrouter_cfg.get("http_referer") or None,
            app_title=openrouter_cfg.get("app_title", "Math Question Judge"),
            extra_body=openrouter_cfg.get("extra_body", {}),
        )

    raise ValueError(f"Desteklenmeyen judge.provider: {provider}. gemini veya openrouter kullan.")
