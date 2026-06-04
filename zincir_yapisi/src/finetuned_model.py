from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def select_generator_system_prompt(gen_cfg: Dict[str, Any], backend: str) -> str:
    """Backend'e göre soru üretici system promptunu seçer.

    Geriye uyumluluk için eski `generator.system_prompt` alanı korunur;
    ancak yeni yapı şu önceliği kullanır:

    - local backend: generator.local.system_prompt -> generator.local_system_prompt -> generator.system_prompt
    - openrouter backend: generator.openrouter.system_prompt -> generator.openrouter_system_prompt -> generator.system_prompt
    """
    backend = str(backend or "local_peft").strip().lower()
    local_aliases = {"local", "local_peft", "local_gemma", "local_gemini", "gemma", "gemini12b", "gemma12b"}
    openrouter_aliases = {"openrouter", "openrouter_api", "api"}

    if backend in local_aliases:
        local_cfg = gen_cfg.get("local", {}) or {}
        return str(
            local_cfg.get("system_prompt")
            or gen_cfg.get("local_system_prompt")
            or gen_cfg.get("system_prompt")
            or ""
        )

    if backend in openrouter_aliases:
        openrouter_cfg = gen_cfg.get("openrouter", {}) or {}
        return str(
            openrouter_cfg.get("system_prompt")
            or gen_cfg.get("openrouter_system_prompt")
            or gen_cfg.get("system_prompt")
            or ""
        )

    return str(gen_cfg.get("system_prompt") or "")


class FineTunedGemmaGenerator:
    """Yerel Gemma/Gemini 12B + LoRA soru üretici.

    Projede önceki yerel soru üretim davranışını korur. Sınıf adı geriye uyumluluk
    için değiştirilmedi; arayüzde "Local Gemma/Gemini 12B" olarak gösterilir.
    """

    provider_name = "local_peft"

    def __init__(
        self,
        base_model_dir: str,
        adapter_dir: str,
        system_prompt: str,
        load_in_4bit: bool = True,
        max_new_tokens: int = 1800,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        attn_implementation: str = "eager",
    ):
        self.system_prompt = system_prompt
        self.base_model_dir = base_model_dir
        self.adapter_dir = adapter_dir
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.model_name = base_model_dir

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_dir,
            trust_remote_code=True,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            bnb_config = None

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_dir,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
        )

        self.model.eval()

    def build_prompt(self, user_request: str, rag_context: str) -> str:
        content = f"""
Aşağıdaki RAG bağlamını kullanarak soru üret.

RAG BAĞLAMI:
{rag_context}

KULLANICI İSTEĞİ:
{user_request}

Ek kurallar:
- RAG bağlamı ilgiliyse mutlaka kullan.
- Bağlam yetersizse bunu belli etmeden, genel matematik bilgisiyle ama müfredata uygun üret.
- İstenen soru ve şık sayısına uy.
- Görsel içerikli sorular için `Görsel Promptu` alanını soru çözümü değil, görsel üretim talimatı olarak yaz.
- Her soru için doğru cevap, çözüm ve zorluk gerekçesi yaz.
""".strip()

        messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": content,
            },
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(self, user_request: str, rag_context: str) -> str:
        prompt = self.build_prompt(user_request, rag_context)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        )

        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Prompt kısmını olabildiğince temizle.
        if "Ek kurallar:" in full_text:
            return full_text.split("Ek kurallar:", 1)[-1].strip()

        return full_text.strip()


class OpenRouterQuestionGenerator:
    """OpenRouter chat completion ile soru üretici.

    Local PEFT generator ile aynı `generate(user_request, rag_context)` arayüzünü
    kullanır; böylece pipeline tarafında generator provider'ı değişse de akış aynı kalır.
    """

    provider_name = "openrouter"

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "google/gemini-3.5-flash",
        system_prompt: str = "",
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: int = 180,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 2400,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Question Generator",
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{api_key_env} bulunamadı. PowerShell içinde şu şekilde ayarla:\n"
                f'$env:{api_key_env}="OPENROUTER_API_KEYIN"'
            )
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.model = model
        self.model_name = model
        self.system_prompt = system_prompt
        self.endpoint = endpoint
        self.timeout_seconds = int(timeout_seconds)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.http_referer = http_referer
        self.app_title = app_title
        self.extra_body = extra_body or {}
        self.last_response: Optional[Dict[str, Any]] = None

    def build_messages(self, user_request: str, rag_context: str) -> list[dict[str, str]]:
        content = f"""
Aşağıdaki RAG bağlamını kullanarak soru üret.

RAG BAĞLAMI:
{rag_context}

KULLANICI İSTEĞİ:
{user_request}

Ek kurallar:
- RAG bağlamı ilgiliyse mutlaka kullan.
- Bağlam yetersizse bunu belli etmeden, genel matematik bilgisiyle ama müfredata uygun üret.
- İstenen soru ve şık sayısına uy.
- Görsel içerikli sorular için `Görsel Promptu` alanını soru çözümü değil, görsel üretim talimatı olarak yaz.
- Her soru için doğru cevap, çözüm ve zorluk gerekçesi yaz.
- Cevap dışında açıklama, selamlama veya markdown kod bloğu kullanma.
""".strip()
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]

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
            raise RuntimeError(f"OpenRouter Question Generator HTTP {exc.code} hatası: {error_body[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Question Generator bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter Question Generator JSON cevabı parse edilemedi: {body[:1000]}") from exc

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

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    def generate(self, user_request: str, rag_context: str) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self.build_messages(user_request, rag_context),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "stream": False,
        }
        payload.update(self.extra_body)
        response = self._post_json(payload)
        self.last_response = response
        return self._strip_markdown_fences(self._extract_message_content(response))


def build_question_generator(config: Dict[str, Any]):
    """config['generator'] içindeki backend'e göre soru üretici oluşturur."""
    gen_cfg = config.get("generator", {}) or {}
    paths = config.get("paths", {}) or {}
    backend = str(gen_cfg.get("backend", "local_peft")).strip().lower()
    system_prompt = select_generator_system_prompt(gen_cfg, backend)

    if backend in {"local", "local_peft", "local_gemma", "local_gemini", "gemma", "gemini12b", "gemma12b"}:
        local_cfg = gen_cfg.get("local", {}) or {}
        return FineTunedGemmaGenerator(
            base_model_dir=local_cfg.get("base_model_dir") or paths.get("base_model_dir"),
            adapter_dir=local_cfg.get("adapter_dir") or paths.get("adapter_dir"),
            system_prompt=system_prompt,
            load_in_4bit=bool(local_cfg.get("load_in_4bit", gen_cfg.get("load_in_4bit", True))),
            max_new_tokens=int(local_cfg.get("max_new_tokens", gen_cfg.get("max_new_tokens", 2400))),
            temperature=float(local_cfg.get("temperature", gen_cfg.get("temperature", 0.7))),
            top_p=float(local_cfg.get("top_p", gen_cfg.get("top_p", 0.9))),
            repetition_penalty=float(local_cfg.get("repetition_penalty", gen_cfg.get("repetition_penalty", 1.05))),
            attn_implementation=local_cfg.get("attn_implementation", gen_cfg.get("attn_implementation", "eager")),
        )

    if backend in {"openrouter", "openrouter_api", "api"}:
        openrouter_cfg = gen_cfg.get("openrouter", {}) or {}
        return OpenRouterQuestionGenerator(
            api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
            model=openrouter_cfg.get("model", gen_cfg.get("model", "google/gemini-3.5-flash")),
            system_prompt=system_prompt,
            endpoint=openrouter_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
            timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
            temperature=float(openrouter_cfg.get("temperature", gen_cfg.get("temperature", 0.7))),
            top_p=float(openrouter_cfg.get("top_p", gen_cfg.get("top_p", 0.9))),
            max_new_tokens=int(
                openrouter_cfg.get(
                    "max_new_tokens",
                    openrouter_cfg.get("max_tokens", gen_cfg.get("max_new_tokens", gen_cfg.get("max_tokens", 2400))),
                )
            ),
            http_referer=openrouter_cfg.get("http_referer") or None,
            app_title=openrouter_cfg.get("app_title", "Math Question Generator"),
            extra_body=openrouter_cfg.get("extra_body", {}),
        )

    raise ValueError(
        f"Desteklenmeyen generator.backend: {backend}. local_peft veya openrouter kullan."
    )
