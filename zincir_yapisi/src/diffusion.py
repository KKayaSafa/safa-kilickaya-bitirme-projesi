from __future__ import annotations

import base64
import json
import ast
import mimetypes
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, unreadable text, wrong formula, "
    "watermark, logo, messy worksheet, extra symbols, incorrect labels"
)


class LocalDiffusionGenerator:
    def __init__(
        self,
        model_dir: str,
        outputs_dir: str = "./outputs/diffusion",
        torch_dtype: str = "float16",
        local_files_only: bool = True,
        enable_attention_slicing: bool = True,
    ):
        # API backend kullanılırken torch/diffusers zorunlu olmasın diye importları
        # burada yapıyoruz.
        import torch
        from diffusers import AutoPipelineForText2Image

        self.torch = torch
        self.model_dir = model_dir
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA görünmüyor. Lokal diffusion CPU'da çok yavaş çalışır. "
                "Önce CUDA'lı PyTorch kurulumunu kontrol et."
            )

        if torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif torch_dtype == "float32":
            dtype = torch.float32
        else:
            dtype = torch.float16

        self.pipe = AutoPipelineForText2Image.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            use_safetensors=True,
            local_files_only=local_files_only,
        ).to("cuda")

        if enable_attention_slicing and hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()

    @staticmethod
    def _extract_svg_markup(text: str) -> str:
        content = (text or "").strip()
        content = re.sub(r"^```(?:svg|html|xml)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        match = re.search(r"<svg[\s\S]*?</svg>", content, flags=re.IGNORECASE)
        if not match:
            raise RuntimeError("SVG/HTML çıktı içinde <svg>...</svg> bulunamadı.")
        return match.group(0)

    def _render_svg_to_png(self, svg_markup: str, out_path: Path) -> str:
        try:
            import cairosvg
        except Exception as exc:
            raise RuntimeError(
                "SVG render için cairosvg kurulu olmalı. `pip install cairosvg` ile kurabilirsin."
            ) from exc
        svg_path = out_path.with_suffix(".svg")
        svg_path.write_text(svg_markup, encoding="utf-8")
        cairosvg.svg2png(url=str(svg_path), write_to=str(out_path))
        self.last_code_path = str(svg_path)
        self.last_language = "svg"
        return str(out_path)

    def generate(
        self,
        prompt: str,
        filename: str = "math_visual.png",
        negative_prompt: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        seed: Optional[int] = None,
        **extra_kwargs: Any,
    ) -> str:
        negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT

        generator = None
        if seed is not None:
            generator = self.torch.Generator(device="cuda").manual_seed(int(seed))

        call_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            **extra_kwargs,
        }
        if generator is not None:
            call_kwargs["generator"] = generator

        with self.torch.inference_mode():
            try:
                image = self.pipe(**call_kwargs).images[0]
            except TypeError as exc:
                # Bazı Diffusers pipeline'ları guidance_scale veya negative_prompt
                # gibi standart SD/SDXL argümanlarını desteklemeyebilir.
                # Bu durumda sadece sorunlu yaygın argümanları çıkarıp bir kez
                # daha deniyoruz; diğer hataları gizlemiyoruz.
                message = str(exc)
                retry_kwargs = dict(call_kwargs)
                changed = False
                for key in ("guidance_scale", "negative_prompt"):
                    if key in message and key in retry_kwargs:
                        retry_kwargs.pop(key, None)
                        changed = True
                if not changed:
                    raise
                image = self.pipe(**retry_kwargs).images[0]

        out_path = self.outputs_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)

        return str(out_path)


class OpenRouterImageGenerator:
    """OpenRouter üzerinden text-to-image model çağıran hafif istemci.

    OpenRouter image generation, OpenAI tarzı /images/generations yerine
    /api/v1/chat/completions endpoint'i ve `modalities` alanı ile çalışır.
    Dönen görsel `choices[0].message.images[*].image_url.url` içinde base64
    data URL olarak gelir.
    """

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "black-forest-labs/flux.2-pro",
        outputs_dir: str = "./outputs/diffusion/openrouter",
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        modalities: Optional[Iterable[str]] = None,
        aspect_ratio: Optional[str] = "1:1",
        image_size: Optional[str] = "1K",
        timeout_seconds: int = 180,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Question Visual Generator",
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
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.endpoint = endpoint
        self.modalities = list(modalities or ["image"])
        self.aspect_ratio = aspect_ratio
        self.image_size = image_size
        self.timeout_seconds = timeout_seconds
        self.http_referer = http_referer
        self.app_title = app_title
        self.extra_body = extra_body or {}
        self.last_response: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_image_generation_prompt(prompt: str) -> str:
        cleaned = (prompt or "").strip()
        return f"""
Türkçe bir matematik sorusu için tek bir eğitim görseli üret.
Bu istek bir soru çözme isteği değildir; yalnızca görsel üretim isteğidir.
Problemi çözme, doğru cevabı yazma, seçenekleri yazma, ipucu verme, adım adım çözüm üretme.
Görsel sade, okunaklı, beyaz/açık arka planlı ve sınıf düzeyine uygun olsun.
Görselde yalnızca soruda kullanılacak şekil, düzenek, tablo, örüntü, ölçü veya etiketler bulunsun.
Türkçe metin gerekiyorsa kısa ve net etiketler kullan.

Görsel açıklaması:
{cleaned}
""".strip()

    @staticmethod
    def _extract_svg_markup(text: str) -> str:
        content = (text or "").strip()
        content = re.sub(r"^```(?:svg|html|xml)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        match = re.search(r"<svg[\s\S]*?</svg>", content, flags=re.IGNORECASE)
        if not match:
            raise RuntimeError("SVG/HTML çıktı içinde <svg>...</svg> bulunamadı.")
        return match.group(0)

    def _render_svg_to_png(self, svg_markup: str, out_path: Path) -> str:
        try:
            import cairosvg
        except Exception as exc:
            raise RuntimeError(
                "SVG render için cairosvg kurulu olmalı. `pip install cairosvg` ile kurabilirsin."
            ) from exc
        svg_path = out_path.with_suffix(".svg")
        svg_path.write_text(svg_markup, encoding="utf-8")
        cairosvg.svg2png(url=str(svg_path), write_to=str(out_path))
        self.last_code_path = str(svg_path)
        self.last_language = "svg"
        return str(out_path)

    def generate(
        self,
        prompt: str,
        filename: str = "math_visual.png",
        negative_prompt: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        **extra_kwargs: Any,
    ) -> str:
        del width, height, num_inference_steps, guidance_scale  # OpenRouter'da model bağımlı.

        full_prompt = self._build_image_generation_prompt(prompt)
        if negative_prompt:
            full_prompt += "\n\nGörselde özellikle kaçınılacak unsurlar: " + negative_prompt.strip()

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an image generation model. Return an image for the user's "
                        "visual prompt. Do not solve math problems. Do not provide a text-only "
                        "solution. Do not reveal answers or multiple-choice options."
                    ),
                },
                {"role": "user", "content": full_prompt},
            ],
            "modalities": self.modalities,
            "stream": False,
        }

        image_config: Dict[str, Any] = {}
        if self.aspect_ratio:
            image_config["aspect_ratio"] = self.aspect_ratio
        if self.image_size:
            image_config["image_size"] = self.image_size
        if seed is not None:
            # Her image modeli seed desteklemeyebilir; OpenRouter destekleyen providera iletir.
            image_config["seed"] = int(seed)
        if image_config:
            payload["image_config"] = image_config

        payload.update(self.extra_body)
        payload.update({k: v for k, v in extra_kwargs.items() if v is not None})

        response = self._post_json(payload)
        self.last_response = response

        image_urls = self._extract_image_urls(response)
        if not image_urls:
            content = self._extract_message_content(response)
            raise RuntimeError(
                "OpenRouter cevabında görsel bulunamadı. "
                "Modelin image output desteklediğini ve modalities değerini kontrol et. "
                f"Metin cevabı: {content[:500]}"
            )

        return self._save_image_url(image_urls[0], filename)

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
            raise RuntimeError(
                f"OpenRouter HTTP {exc.code} hatası: {error_body[:1000]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter JSON cevabı parse edilemedi: {body[:1000]}") from exc

    @staticmethod
    def _extract_message_content(response: Dict[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False)

    @staticmethod
    def _extract_image_urls(response: Dict[str, Any]) -> List[str]:
        urls: List[str] = []
        for choice in response.get("choices") or []:
            message = choice.get("message") or {}

            for image in message.get("images") or []:
                image_url_obj = image.get("image_url") or image.get("imageUrl") or {}
                url = image_url_obj.get("url") if isinstance(image_url_obj, dict) else None
                if url:
                    urls.append(url)

            # Bazı OpenAI-uyumlu cevaplarda content liste halinde gelebilir.
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    image_url_obj = part.get("image_url") or part.get("imageUrl") or {}
                    url = image_url_obj.get("url") if isinstance(image_url_obj, dict) else None
                    if url:
                        urls.append(url)
        return urls

    def _save_image_url(self, image_url: str, filename: str) -> str:
        safe_name = _safe_filename(filename)
        out_path = self.outputs_dir / safe_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if image_url.startswith("data:"):
            header, encoded = image_url.split(",", 1)
            mime_match = re.match(r"data:([^;]+);base64", header)
            mime_type = mime_match.group(1) if mime_match else "image/png"
            suffix = mimetypes.guess_extension(mime_type) or ".png"
            if out_path.suffix == "":
                out_path = out_path.with_suffix(suffix)
            image_bytes = base64.b64decode(encoded)
            out_path.write_bytes(image_bytes)
            return str(out_path)

        if image_url.startswith("http://") or image_url.startswith("https://"):
            with urllib.request.urlopen(image_url, timeout=self.timeout_seconds) as resp:
                image_bytes = resp.read()
                mime_type = resp.headers.get_content_type()
            if out_path.suffix == "":
                out_path = out_path.with_suffix(mimetypes.guess_extension(mime_type) or ".png")
            out_path.write_bytes(image_bytes)
            return str(out_path)

        # Güvenlik ağı: çıplak base64 dönme ihtimalini de destekle.
        if out_path.suffix == "":
            out_path = out_path.with_suffix(".png")
        out_path.write_bytes(base64.b64decode(image_url))
        return str(out_path)



class OpenRouterCodeImageGenerator:
    """OpenRouter ile görsel kodu yazdırıp kodu çalıştırarak görsel üretir.

    Bu backend text-to-image değildir. Seçilen OpenRouter modeli, görsel promptundan
    Python/matplotlib kodu veya SVG üretir; çıktı güvenli şekilde render edilip PNG olarak
    kaydedilir. Üretilen kaynak dosya da görselin yanında saklanır.
    """

    ALLOWED_IMPORTS = {
        "math",
        "random",
        "statistics",
        "numpy",
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.patches",
        "matplotlib.lines",
        "matplotlib.ticker",
    }
    FORBIDDEN_NAMES = {
        "eval",
        "exec",
        "compile",
        "input",
        "open",
        "__import__",
        "globals",
        "locals",
        "vars",
    }
    FORBIDDEN_IMPORT_ROOTS = {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "requests",
        "urllib",
        "pathlib",
        "builtins",
        "importlib",
        "pickle",
    }

    def __init__(
        self,
        api_key_env: str = "OPENROUTER_API_KEY",
        model: str = "google/gemini-3.5-flash",
        outputs_dir: str = "./outputs/diffusion/openrouter_code",
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout_seconds: int = 180,
        execution_timeout_seconds: int = 30,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2400,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "Math Code Visual Generator",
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
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.endpoint = endpoint
        self.timeout_seconds = int(timeout_seconds)
        self.execution_timeout_seconds = int(execution_timeout_seconds)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.http_referer = http_referer
        self.app_title = app_title
        self.extra_body = extra_body or {}
        self.last_response: Optional[Dict[str, Any]] = None
        self.last_code_path: Optional[str] = None
        self.last_language: Optional[str] = None
        self.last_stdout: str = ""
        self.last_stderr: str = ""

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
    def _extract_json_object(text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        if text.startswith("{") and text.endswith("}"):
            return text
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    @staticmethod
    def _extract_code_fence(text: str) -> Tuple[str, str]:
        match = re.search(r"```(python|py)?\s*(.*?)```", text or "", flags=re.IGNORECASE | re.DOTALL)
        if match:
            return "python", match.group(2).strip()
        return "python", (text or "").strip()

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
            raise RuntimeError(f"OpenRouter Code Visual HTTP {exc.code} hatası: {error_body[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Code Visual bağlantı hatası: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenRouter Code Visual JSON cevabı parse edilemedi: {body[:1000]}") from exc

    def _build_code_prompt(self, prompt: str, width: int, height: int) -> str:
        return f"""
Sen bir matematik eğitim görseli üreten kod/SVG yazıcısısın.
Aşağıdaki görsel açıklamasına göre tek bir PNG görsele dönüştürülebilecek kaynak üret.

GÖRSEL AÇIKLAMASI:
{prompt}

Zorunlu kurallar:
- Çıktı yalnızca geçerli JSON olsun; markdown kod bloğu kullanma.
- JSON şeması: {{"language":"python", "code":"..."}}
- Kod Python 3 ve matplotlib ile çalışmalı.
- Kodda dosya sistemi, internet, subprocess, os, sys, socket, requests, urllib, open/eval/exec kullanma.
- Kod, en sonda fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight") veya plt.savefig(OUTPUT_PATH, ...) ile görseli kaydetmeli.
- OUTPUT_PATH değişkeni sistem tarafından verilecek; kod bu değişkeni değiştirmemeli.
- Görsel boyutu yaklaşık {width}x{height} piksel oranına uygun olsun.
- Beyaz/açık arka plan, temiz çizgiler, okunaklı kısa Türkçe etiketler kullan.
- Sorunun cevabını, çözümünü, şıkları veya açık ipucunu görsele yazma.
- Gereksiz dekoratif nesne, logo, filigran veya kalabalık arka plan ekleme.
""".strip()

    def _request_code(self, prompt: str, width: int, height: int) -> Tuple[str, str]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You write safe Python matplotlib code or SVG for educational math visuals. "
                        "Return only JSON with language and code. Never solve the math problem."
                    ),
                },
                {"role": "user", "content": self._build_code_prompt(prompt, width, height)},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        payload.update(self.extra_body)
        response = self._post_json(payload)
        self.last_response = response
        text = self._extract_message_content(response)
        try:
            data = json.loads(self._extract_json_object(text))
            language = str(data.get("language", "python")).strip().lower()
            code = str(data.get("code", "")).strip()
            if not code:
                raise ValueError("JSON içinde code alanı boş")
            return language, code
        except Exception:
            language, code = self._extract_code_fence(text)
            if not code:
                raise RuntimeError(f"OpenRouter Code Visual modeli kod döndürmedi. Cevap: {text[:800]}")
            return language, code

    def _validate_python_code(self, code: str) -> None:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise RuntimeError(f"Üretilen Python kodunda sözdizimi hatası: {exc}") from exc

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    names = [node.module or ""]
                for name in names:
                    root = name.split(".", 1)[0]
                    if root in self.FORBIDDEN_IMPORT_ROOTS or name not in self.ALLOWED_IMPORTS:
                        raise RuntimeError(f"Kod görsel backend'i güvenlik nedeniyle bu import'a izin vermiyor: {name}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in self.FORBIDDEN_NAMES:
                    raise RuntimeError(f"Kod görsel backend'i güvenlik nedeniyle bu çağrıya izin vermiyor: {func.id}")
                if isinstance(func, ast.Attribute) and func.attr.startswith("__"):
                    raise RuntimeError("Kod görsel backend'i dunder attribute çağrılarına izin vermiyor.")
            elif isinstance(node, ast.Name):
                if node.id.startswith("__"):
                    raise RuntimeError("Kod görsel backend'i dunder isim kullanımına izin vermiyor.")

        if "OUTPUT_PATH" not in code:
            raise RuntimeError("Üretilen kod OUTPUT_PATH değişkenine kayıt yapmıyor görünüyor.")

    @staticmethod
    def _extract_svg_markup(text: str) -> str:
        content = (text or "").strip()
        content = re.sub(r"^```(?:svg|html|xml)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        match = re.search(r"<svg[\s\S]*?</svg>", content, flags=re.IGNORECASE)
        if not match:
            raise RuntimeError("SVG/HTML çıktı içinde <svg>...</svg> bulunamadı.")
        return match.group(0)

    def _render_svg_to_png(self, svg_markup: str, out_path: Path) -> str:
        try:
            import cairosvg
        except Exception as exc:
            raise RuntimeError(
                "SVG render için cairosvg kurulu olmalı. `pip install cairosvg` ile kurabilirsin."
            ) from exc
        svg_path = out_path.with_suffix(".svg")
        svg_path.write_text(svg_markup, encoding="utf-8")
        cairosvg.svg2png(url=str(svg_path), write_to=str(out_path))
        self.last_code_path = str(svg_path)
        self.last_language = "svg"
        return str(out_path)

    def generate(
        self,
        prompt: str,
        filename: str = "math_visual.png",
        negative_prompt: Optional[str] = None,
        width: Optional[int] = 1024,
        height: Optional[int] = 1024,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        **extra_kwargs: Any,
    ) -> str:
        del negative_prompt, num_inference_steps, guidance_scale, seed, extra_kwargs
    
        safe_name = _safe_filename(filename)
    
        # ÖNEMLİ: out_path absolute path olmalı.
        out_path = (self.outputs_dir / safe_name).resolve()
    
        if out_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
            out_path = out_path.with_suffix(".png")
    
        # SVG istense bile final çıktı PNG olsun.
        if out_path.suffix.lower() == ".svg":
            out_path = out_path.with_suffix(".png")
    
        out_path.parent.mkdir(parents=True, exist_ok=True)
    
        language, code = self._request_code(
            prompt=prompt,
            width=int(width or 1024),
            height=int(height or 1024),
        )
    
        normalized_language = language.lower().strip()
    
        if normalized_language in {"svg", "html", "xml"}:
            svg_markup = self._extract_svg_markup(code)
            return self._render_svg_to_png(svg_markup, out_path)
    
        if normalized_language not in {"python", "py", "matplotlib"}:
            raise RuntimeError(
                "OpenRouter Code Visual şu an Python/matplotlib veya SVG çıktısını destekler. "
                f"Modelin döndürdüğü dil: {language}"
            )
    
        self._validate_python_code(code)
    
        # ÖNEMLİ: code_path de absolute path olmalı.
        code_path = out_path.with_suffix(".py").resolve()
        code_path.parent.mkdir(parents=True, exist_ok=True)
    
        # Bu preamble, OpenRouter'dan gelen koddan önce çalışır.
        # OUTPUT_PATH absolute verildiği için fig.savefig yanlış klasöre kaydetmez.
        preamble = (
            "from pathlib import Path\n"
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib as mpl\n"
            "mpl.rcParams['text.usetex'] = False\n"
            "mpl.rcParams['font.family'] = 'DejaVu Sans'\n"
            f"OUTPUT_PATH = {str(out_path)!r}\n"
            "Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)\n"
        )
    
        # Model savefig yapmayı unutursa en sonda aktif figürü kaydetmeyi dener.
        postamble = (
            "\n"
            "try:\n"
            "    from pathlib import Path as _Path\n"
            "    if (not _Path(OUTPUT_PATH).exists()) or _Path(OUTPUT_PATH).stat().st_size <= 0:\n"
            "        import matplotlib.pyplot as plt\n"
            "        _fig = plt.gcf()\n"
            "        _fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches='tight')\n"
            "except Exception as _auto_save_error:\n"
            "    raise RuntimeError(f'Otomatik görsel kaydetme başarısız: {_auto_save_error}')\n"
        )
    
        full_code = preamble + "\n" + code + "\n" + postamble
        code_path.write_text(full_code, encoding="utf-8")
    
        self.last_code_path = str(code_path)
        self.last_language = "python"
    
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
    
        completed = subprocess.run(
            [sys.executable, str(code_path)],
            cwd=str(code_path.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=self.execution_timeout_seconds,
        )
    
        self.last_stdout = completed.stdout or ""
        self.last_stderr = completed.stderr or ""
    
        if completed.returncode != 0:
            raise RuntimeError(
                "OpenRouter tarafından üretilen görsel kodu çalışırken hata verdi. "
                f"Kod: {code_path}\n"
                f"STDOUT: {self.last_stdout[:2000]}\n"
                f"STDERR: {self.last_stderr[:4000]}"
            )
    
        if not out_path.exists() or out_path.stat().st_size <= 0:
            raise RuntimeError(
                "OpenRouter tarafından üretilen kod çalıştı ama beklenen görsel dosyası oluşmadı. "
                f"Beklenen çıktı: {out_path}\n"
                f"Kod: {code_path}\n"
                f"STDOUT: {self.last_stdout[:2000]}\n"
                f"STDERR: {self.last_stderr[:4000]}"
            )
    
        return str(out_path)


def _selected_diffusion_backends(diffusion_cfg: Dict[str, Any]) -> List[str]:
    """Config geriye uyumlu kalsın diye hem eski `backend` hem yeni `selected_backends` alanını destekler."""
    selected = diffusion_cfg.get("selected_backends")
    if selected is None:
        selected = diffusion_cfg.get("backends")
    if selected is None:
        backend = diffusion_cfg.get("backend", "local_diffusers")
        selected = [backend]
    if isinstance(selected, str):
        selected = [selected]
    normalized: List[str] = []
    for item in selected or []:
        value = str(item).strip().lower()
        if value in {"local", "local_diffusion", "local_diffusers", "diffusers"}:
            value = "local_diffusers"
        elif value in {"api", "openrouter", "openrouter_api"}:
            value = "openrouter"
        elif value in {"openrouter_code", "code", "code_openrouter", "openrouter_code_image", "openrouter_coded_visual"}:
            value = "openrouter_code"
        else:
            value = value
        if value and value not in normalized:
            normalized.append(value)
    return normalized


def build_diffusion_generators(config: Dict[str, Any]) -> Dict[str, Any]:
    """Seçili tüm görsel üretim backend'lerini oluşturur.

    Yeni akışta bir görsel promptu için aynı anda hem OpenRouter hem local diffusion
    üretimi yapılabilir. Dönüş değeri backend adı -> generator sözlüğüdür.
    """
    diffusion_cfg = config.get("diffusion", {}) or {}
    paths = config.get("paths", {}) or {}

    if not diffusion_cfg.get("enabled", False):
        return {}

    selected = _selected_diffusion_backends(diffusion_cfg)
    if not selected:
        return {}

    base_outputs_dir = Path(diffusion_cfg.get("outputs_dir") or paths.get("outputs_dir", "./outputs"))
    generators: Dict[str, Any] = {}

    for backend in selected:
        if backend == "local_diffusers":
            local_cfg = diffusion_cfg.get("local", {}) or {}
            model_dir = local_cfg.get("model_dir") or paths.get("diffusion_model_dir")
            if not model_dir:
                raise ValueError(
                    "Local diffusion seçildi ama paths.diffusion_model_dir veya "
                    "diffusion.local.model_dir tanımlı değil."
                )
            generators[backend] = LocalDiffusionGenerator(
                model_dir=model_dir,
                outputs_dir=local_cfg.get("outputs_dir") or str(base_outputs_dir / "diffusion" / "local"),
                torch_dtype=diffusion_cfg.get("torch_dtype", "float16"),
                local_files_only=bool(local_cfg.get("local_files_only", True)),
                enable_attention_slicing=bool(local_cfg.get("enable_attention_slicing", True)),
            )
            continue

        if backend == "openrouter":
            openrouter_cfg = diffusion_cfg.get("openrouter", {}) or {}
            generators[backend] = OpenRouterImageGenerator(
                api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                model=openrouter_cfg.get("model", "black-forest-labs/flux.2-pro"),
                outputs_dir=openrouter_cfg.get("outputs_dir") or str(base_outputs_dir / "diffusion" / "openrouter"),
                endpoint=openrouter_cfg.get(
                    "endpoint", "https://openrouter.ai/api/v1/chat/completions"
                ),
                modalities=openrouter_cfg.get("modalities", ["image"]),
                aspect_ratio=openrouter_cfg.get("aspect_ratio", "1:1"),
                image_size=openrouter_cfg.get("image_size", "1K"),
                timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
                http_referer=openrouter_cfg.get("http_referer") or None,
                app_title=openrouter_cfg.get("app_title", "Math Question Visual Generator"),
                extra_body=openrouter_cfg.get("extra_body", {}),
            )
            continue

        if backend == "openrouter_code":
            code_cfg = diffusion_cfg.get("openrouter_code", {}) or {}
            generators[backend] = OpenRouterCodeImageGenerator(
                api_key_env=code_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
                model=code_cfg.get("model", "google/gemini-3.5-flash"),
                outputs_dir=code_cfg.get("outputs_dir") or str(base_outputs_dir / "diffusion" / "openrouter_code"),
                endpoint=code_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
                timeout_seconds=int(code_cfg.get("timeout_seconds", 180)),
                execution_timeout_seconds=int(code_cfg.get("execution_timeout_seconds", 30)),
                temperature=float(code_cfg.get("temperature", 0.2)),
                top_p=float(code_cfg.get("top_p", 0.9)),
                max_tokens=int(code_cfg.get("max_tokens", 2400)),
                http_referer=code_cfg.get("http_referer") or None,
                app_title=code_cfg.get("app_title", "Math Code Visual Generator"),
                extra_body=code_cfg.get("extra_body", {}),
            )
            continue

        raise ValueError(
            "Desteklenmeyen diffusion backend: "
            f"{backend}. local_diffusers, openrouter veya openrouter_code kullan."
        )

    return generators


def build_diffusion_generator(config: Dict[str, Any]):
    """Eski tek-backend çağrıları için geriye uyumlu yardımcı."""
    generators = build_diffusion_generators(config)
    if not generators:
        return None
    return next(iter(generators.values()))


def build_backend_filename(filename: str, backend: str, multi_backend: bool = False) -> str:
    """Aynı soru için birden fazla backend çıktı ürettiğinde dosya çakışmasını önler."""
    safe = _safe_filename(filename)
    if not multi_backend:
        return safe
    path = Path(safe)
    suffix = path.suffix or ".png"
    stem = path.stem if path.suffix else path.name
    clean_backend = re.sub(r"[^A-Za-z0-9_.-]+", "_", backend.strip().lower())
    return f"{stem}_{clean_backend}{suffix}"


def _safe_filename(filename: str) -> str:
    cleaned = filename.strip().replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", cleaned)
    return cleaned or "math_visual.png"
