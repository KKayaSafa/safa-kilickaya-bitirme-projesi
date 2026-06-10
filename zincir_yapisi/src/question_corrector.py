from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from google import genai


DEFAULT_CORRECTOR_SYSTEM_PROMPT = """
Sen deneyimli bir Türk matematik öğretmeni, ölçme-değerlendirme uzmanı ve soru metni düzeltme asistanısın.
Görevin, daha önce üretilmiş çoktan seçmeli matematik sorularını son kez kontrol ederek yalnızca gerekli düzeltmeleri yapmaktır.

Düzeltme kapsamı:
- Soru formatı bozukluklarını düzelt.
- Şık etiketleri iki kere yazılmışsa düzelt. Örnek: "A) A) 2^5" veya "A.A) 2^5" yerine yalnızca "A) 2^5" yaz.
- Doğru Cevap alanındaki harfin gerçekten doğru şıkla uyumlu olup olmadığını kontrol et.
- Soru matematiksel olarak doğru, şıklarda doğru cevap var ve çözüm doğru olmasına rağmen `Doğru Cevap:` alanında yanlış harf yazılmışsa harfi düzelt.
- Çözüm ile doğru cevap alanı çelişiyorsa çözüm ve şıkları birlikte kontrol ederek en tutarlı doğru cevabı belirle.
- Birden fazla doğru şık varsa soruyu tek doğru cevap olacak şekilde düzelt.
- Soru kökü, şıklar, çözüm ve zorluk gerekçesi arasında çelişki varsa gider.
- Görsel içerikli sorularda `Görsel`, `Görsel Promptu`, `Soru Metni`, şıklar ve çözüm alanlarını koru; görsel promptu soru çözümüne dönüşmüşse onu yalnızca görsel üretim talimatı olacak şekilde düzelt.
- Şık sayısı ve soru sayısı istenen formatla uyumlu kalmalıdır.

Çok önemli kurallar:
- Yeni soru üretme; mevcut soruları düzelt.
- Gereksiz yaratıcı değişiklik yapma; doğru olan kısımları mümkün olduğunca koru.
- Soru sayısını değiştirme.
- Soru sırasını değiştirme.
- Her soruda zorunlu alanları koru: `Soru N:`, `Görsel:`, `Görsel Promptu:`, `Soru Metni:`, şıklar, `Doğru Cevap:`, `Çözüm:`, `Zorluk Gerekçesi:`.
- Cevapta markdown kod bloğu kullanma.
- `corrected_questions` içinde yalnızca düzeltilmiş soru metinleri yer almalıdır; açıklama veya rapor yazma.
- Matematiksel ifadelerde gereksiz LaTeX kullanımından kaçın; üslü sayıları mümkünse 2^5, 3^-2 gibi sade metin formatında yaz.
""".strip()


class BaseQuestionCorrector:
    provider_name = "base"

    def __init__(
        self,
        model: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 12000,
    ):
        self.model = model
        self.model_name = model
        self.system_prompt = system_prompt or DEFAULT_CORRECTOR_SYSTEM_PROMPT
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"^```(?:json|text|markdown)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @staticmethod
    def _extract_json_object(text: str) -> str:
        text = BaseQuestionCorrector._strip_markdown_fences(text)
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        return match.group(0) if match else text

    def _build_prompt(
        self,
        user_request: str,
        rag_context: str,
        generated_questions: str,
        judge_result: Optional[Dict[str, Any]] = None,
    ) -> str:
        judge_json = json.dumps(judge_result or {}, ensure_ascii=False, indent=2)
        return f"""
Aşağıdaki matematik soruları, soru üretim zincirinden gelen ham çıktıdır. Bu çıktıyı LLM Judge değerlendirmesini de dikkate alarak son kez düzelt.

KULLANICI İSTEĞİ:
{user_request}

RAG BAĞLAMI:
{rag_context}

LLM JUDGE ÇIKTISI:
{judge_json}

DÜZELTİLECEK SORULAR:
{generated_questions}

Düzeltirken özellikle şunları kontrol et:
1. Soru sayısı, şık sayısı ve zorunlu alan formatı korunuyor mu?
2. Şık etiketleri tek defa mı yazılmış? Örneğin A) A) veya A.A) gibi tekrarlar var mı?
3. Doğru Cevap alanındaki harf, gerçekten doğru olan şıkla ve çözümle uyumlu mu?
4. Çözümde bulunan sonuç ile belirtilen doğru cevap aynı mı?
5. Birden fazla doğru şık veya hiç doğru şık olmaması gibi kritik hata var mı?
6. Görsel içerikli sorularda Görsel Promptu çözüm/cevap içermeden yalnızca görsel üretim talimatı olarak kalıyor mu?
7. Matematiksel ifadeler ve Türkçe anlatım öğrenci seviyesine uygun, açık ve tutarlı mı?

Sadece geçerli JSON döndür. JSON dışında açıklama yazma.

JSON şeması:
{{
  "corrected_questions": "Düzeltilmiş tüm soru metni. Zorunlu formatı koru.",
  "changed": true,
  "summary": "Yapılan düzeltmelerin kısa özeti",
  "changes": [
    {{"question_number": 1, "issue": "tespit edilen sorun", "fix": "yapılan düzeltme"}}
  ]
}}
""".strip()

    def _generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def correct(
        self,
        user_request: str,
        rag_context: str,
        generated_questions: str,
        judge_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prompt = self._build_prompt(user_request, rag_context, generated_questions, judge_result)
        text = self._generate_text(prompt)
        json_text = self._extract_json_object(text)
        try:
            data = json.loads(json_text)
        except Exception:
            # Model JSON dışı cevap verirse, metni doğrudan düzeltilmiş soru çıktısı olarak kullan.
            data = {
                "corrected_questions": self._strip_markdown_fences(text),
                "changed": None,
                "summary": "Corrector JSON formatında cevap döndürmedi; metin çıktısı düzeltilmiş soru olarak kullanıldı.",
                "changes": [],
                "raw_response": text,
            }

        corrected = str(data.get("corrected_questions") or "").strip()
        if not corrected:
            corrected = generated_questions
            data["corrected_questions"] = corrected
            data["changed"] = False
            data["summary"] = data.get("summary") or "Düzeltici boş çıktı döndürdüğü için ham soru metni korundu."

        data["provider"] = self.provider_name
        data["model"] = self.model
        data["original_questions"] = generated_questions
        return data


class GeminiQuestionCorrector(BaseQuestionCorrector):
    provider_name = "gemini"

    def __init__(
        self,
        api_key_env: str = "GEMINI_API_KEY",
        model: str = "gemini-2.5-flash",
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 12000,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="API_KEYIN"'
            )
        super().__init__(model=model, system_prompt=system_prompt, temperature=temperature, max_tokens=max_tokens)
        self.api_key_env = api_key_env
        self.client = genai.Client(api_key=api_key)

    def _generate_text(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=self.system_prompt + "\n\n" + prompt,
        )
        return (response.text or "").strip()


class OpenRouterQuestionCorrector(BaseQuestionCorrector):
    provider_name = "openrouter"

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "google/gemini-2.5-flash",
        system_prompt: Optional[str] = None,
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: int = 180,
        temperature: float = 0.0,
        max_tokens: int = 12000,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Question Corrector",
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="OPENROUTER_API_KEYIN"'
            )
        super().__init__(model=model, system_prompt=system_prompt, temperature=temperature, max_tokens=max_tokens)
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
            raise RuntimeError(f"OpenRouter Question Corrector HTTP {exc.code} hatası: {error_body[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Question Corrector bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter Question Corrector JSON cevabı parse edilemedi: {body[:1000]}") from exc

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
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(parts)
        return json.dumps(content, ensure_ascii=False)

    def _generate_text(self, prompt: str) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        payload.update(self.extra_body)
        response = self._post_json(payload)
        self.last_response = response
        return self._extract_message_content(response).strip()


def build_question_corrector(config: Dict[str, Any]):
    corrector_cfg = config.get("question_corrector", {}) or {}
    if not corrector_cfg.get("enabled", False):
        return None

    provider = str(corrector_cfg.get("provider", "openrouter")).strip().lower()
    system_prompt = str(corrector_cfg.get("system_prompt") or DEFAULT_CORRECTOR_SYSTEM_PROMPT)
    temperature = float(corrector_cfg.get("temperature", 0.0))
    max_tokens = int(corrector_cfg.get("max_tokens", 12000))

    if provider == "gemini":
        gemini_cfg = corrector_cfg.get("gemini", {}) or {}
        return GeminiQuestionCorrector(
            api_key_env=gemini_cfg.get("api_key_env", corrector_cfg.get("api_key_env", "GEMINI_API_KEY")),
            model=gemini_cfg.get("model", corrector_cfg.get("model", "gemini-2.5-flash")),
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if provider in {"openrouter", "openrouter_api", "api"}:
        openrouter_cfg = corrector_cfg.get("openrouter", {}) or {}
        return OpenRouterQuestionCorrector(
            api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
            model=openrouter_cfg.get("model", corrector_cfg.get("model", "google/gemini-2.5-flash")),
            system_prompt=system_prompt,
            endpoint=openrouter_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
            timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
            temperature=temperature,
            max_tokens=int(openrouter_cfg.get("max_tokens", max_tokens)),
            http_referer=openrouter_cfg.get("http_referer") or None,
            app_title=openrouter_cfg.get("app_title", "Math Question Corrector"),
            extra_body=openrouter_cfg.get("extra_body", {}),
        )

    raise ValueError(f"Bilinmeyen question_corrector provider: {provider}")
