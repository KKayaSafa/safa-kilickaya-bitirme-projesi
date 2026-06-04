from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from google import genai
from PIL import Image


def _strip_json_fence(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> str:
    text = _strip_json_fence(text)
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _image_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


class BaseVLMJudge:
    provider_name = "base"

    def __init__(self, model: str):
        self.model = model

    def _build_prompt(
        self,
        question_text: str,
        expected_purpose: str = "Matematik sorusunu destekleyen görsel",
    ) -> str:
        return f"""
Sen bir eğitim materyali görsel kalite uzmanısın.
Aşağıdaki görseli, verilen matematik sorusu açısından değerlendir.

SORU / İÇERİK:
{question_text}

GÖRSELİN AMACI:
{expected_purpose}

Kriterler:
1. Görsel matematik sorusuyla ilişkili mi?
2. Görseldeki yazılar okunaklı mı?
3. Görsel öğrenciyi yanıltıyor mu?
4. Görsel pedagojik olarak uygun mu?
5. Görselde hatalı matematiksel ifade var mı?
6. Görsel soru bankası için kullanılabilir kalitede mi?
7. Görsel doğru cevabı, şıkları veya çözüm ipucunu açıkça ele veriyor mu?

Sadece geçerli JSON döndür.
Markdown bloğu kullanma.

JSON şeması:
{{
  "score": 0-100,
  "accepted": true/false,
  "summary": "kısa değerlendirme",
  "errors": ["hata listesi"],
  "fix_suggestions": ["öneri listesi"]
}}
""".strip()

    def _normalize_result(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict):
            data = {}
        try:
            score = max(0.0, min(100.0, float(data.get("score", 0))))
        except Exception:
            score = 0.0
        data["score"] = round(score, 2)
        data["accepted"] = bool(data.get("accepted", score >= 80))
        data.setdefault("summary", "")
        data.setdefault("errors", [])
        data.setdefault("fix_suggestions", [])
        data["provider"] = self.provider_name
        data["model"] = self.model
        return data

    def _parse_json_result(self, text: str) -> Dict[str, Any]:
        json_text = _extract_json_object(text)
        try:
            return self._normalize_result(json.loads(json_text))
        except Exception:
            return self._normalize_result(
                {
                    "score": 0,
                    "accepted": False,
                    "summary": f"{self.provider_name} VLM cevabı JSON parse edilemedi.",
                    "errors": ["JSON parse hatası"],
                    "fix_suggestions": ["VLM judge prompt'unu, model seçimini veya provider ayarını kontrol et."],
                    "raw_response": text,
                }
            )


class GeminiVLMJudge(BaseVLMJudge):
    provider_name = "gemini"

    def __init__(
        self,
        api_key_env: str = "GEMINI_API_KEY",
        model: str = "gemini-2.5-flash",
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="API_KEYIN"'
            )
        super().__init__(model=model)
        self.api_key_env = api_key_env
        self.client = genai.Client(api_key=api_key)

    def judge_image(
        self,
        image_path: str,
        question_text: str,
        expected_purpose: str = "Matematik sorusunu destekleyen görsel",
    ) -> Dict[str, Any]:
        path = Path(image_path)
        if not path.exists():
            return self._normalize_result(
                {
                    "score": 0,
                    "accepted": False,
                    "summary": f"Görsel bulunamadı: {image_path}",
                    "errors": ["image_path geçersiz"],
                }
            )

        image = Image.open(path)
        prompt = self._build_prompt(question_text, expected_purpose)
        response = self.client.models.generate_content(model=self.model, contents=[image, prompt])
        return self._parse_json_result((response.text or "").strip())


class OpenRouterVLMJudge(BaseVLMJudge):
    provider_name = "openrouter"

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "google/gemini-3.5-flash",
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: int = 180,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Visual Judge",
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="OPENROUTER_API_KEYIN"'
            )
        super().__init__(model=model)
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
            raise RuntimeError(f"OpenRouter VLM Judge HTTP {exc.code} hatası: {error_body[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter VLM Judge bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter VLM Judge JSON cevabı parse edilemedi: {body[:1000]}") from exc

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

    def judge_image(
        self,
        image_path: str,
        question_text: str,
        expected_purpose: str = "Matematik sorusunu destekleyen görsel",
    ) -> Dict[str, Any]:
        path = Path(image_path)
        if not path.exists():
            return self._normalize_result(
                {
                    "score": 0,
                    "accepted": False,
                    "summary": f"Görsel bulunamadı: {image_path}",
                    "errors": ["image_path geçersiz"],
                }
            )

        prompt = self._build_prompt(question_text, expected_purpose)
        data_url = _image_to_data_url(image_path)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict visual quality judge for Turkish math questions. "
                        "Return only valid JSON. Do not use markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            "temperature": 0,
            "stream": False,
        }
        payload.update(self.extra_body)
        response = self._post_json(payload)
        self.last_response = response
        text = self._extract_message_content(response).strip()
        return self._parse_json_result(text)


def build_vlm_judge(config: Dict[str, Any]):
    vlm_cfg = config.get("vlm_judge", {}) or {}
    if not vlm_cfg.get("enabled", False):
        return None

    provider = str(vlm_cfg.get("provider", "gemini")).lower()
    if provider == "gemini":
        gemini_cfg = vlm_cfg.get("gemini", {}) or {}
        return GeminiVLMJudge(
            api_key_env=gemini_cfg.get("api_key_env", vlm_cfg.get("api_key_env", "GEMINI_API_KEY")),
            model=gemini_cfg.get("model", vlm_cfg.get("model", "gemini-2.5-flash")),
        )

    if provider in {"openrouter", "openrouter_api"}:
        openrouter_cfg = vlm_cfg.get("openrouter", {}) or {}
        return OpenRouterVLMJudge(
            api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
            model=openrouter_cfg.get("model", vlm_cfg.get("model", "google/gemini-3.5-flash")),
            endpoint=openrouter_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
            timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
            http_referer=openrouter_cfg.get("http_referer") or None,
            app_title=openrouter_cfg.get("app_title", "Math Visual Judge"),
            extra_body=openrouter_cfg.get("extra_body", {}),
        )

    raise ValueError(f"Desteklenmeyen vlm_judge.provider: {provider}. gemini veya openrouter kullan.")
