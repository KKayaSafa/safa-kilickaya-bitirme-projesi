from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.diffusion import OpenRouterImageGenerator


EXPONENTIAL_QUESTION_VISUAL_PROMPT = """
Sen, Türkçe matematik soru üretim zincirinin yalnızca GÖRSEL ÜRETİM halkasında çalışan bir text-to-image modelisin.
Aşağıdaki yeni nesil üslü sayılar sorusu için öğrencinin soruyu anlamasını kolaylaştıracak temiz bir eğitim görseli üret.

Üretilmiş soru metni:
"Bir teknoloji okulunda düzenlenen robotik atölyesinde öğrenciler, kare biçimli bir pistin üzerine küçük sensörler yerleştiriyor. Pist 4 aşamalı bir plana göre hazırlanıyor. 1. aşamada 2 sensör, 2. aşamada 2^2 sensör, 3. aşamada 2^3 sensör ve 4. aşamada 2^4 sensör kullanılıyor. Buna göre öğrencilerden, pistte kullanılan toplam sensör sayısını üslü ifadelerden yararlanarak bulmaları isteniyor."

Görselin amacı:
- Sorunun cevabını vermeden, 4 aşamalı sensör yerleşimini görselleştir.
- Öğrencinin 2, 2^2, 2^3 ve 2^4 ifadelerinin artış düzenini fark etmesini sağla.
- Görsel yeni nesil matematik sorusu tarzında; sade, anlaşılır ve sınav kitapçığına uygun olsun.

Görsel düzeni:
- Beyaz ya da açık renkli temiz arka plan kullan.
- Ortada üstten bakışla çizilmiş kare biçimli basit bir robotik pist / çalışma alanı olsun.
- Alanı soldan sağa doğru 4 kutuya veya 4 bölüme ayır.
- Bölümlerin başlıkları Türkçe olsun: "1. Aşama", "2. Aşama", "3. Aşama", "4. Aşama".
- Her bölümde küçük sensör noktaları veya sensör ikonları göster.
- Bölümlerin altına sırasıyla şu üslü ifadeleri yaz: "2", "2^2", "2^3", "2^4".
- Sensör sayısı görselde yaklaşık olarak artan şekilde temsil edilsin; özellikle 4. bölüm en kalabalık görünsün.
- Küçük bir yön oku ekle ve üzerine "aşamalar ilerledikçe sensör sayısı artar" yaz.

Önemli kısıtlar:
- Nihai toplamı veya doğru cevabı yazma.
- Çoktan seçmeli şıklar ekleme.
- Çözüm adımları, eşitlik zinciri veya sonuç formülü yazma.
- Gereksiz dekorasyon, logo, filigran veya marka kullanma.
- Metinler Türkçe, kısa ve okunaklı olsun.
- El yazısı tarzı kullanma; temiz ders kitabı / sınav görseli tarzında üret.
""".strip()


def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="OpenRouter text-to-image/diffusion modelini üslü sayılar görseliyle test eder."
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default=None, help="OpenRouter image-output model id")
    parser.add_argument("--filename", default="openrouter_uslu_sayilar_test.png")
    parser.add_argument("--aspect-ratio", default=None)
    parser.add_argument("--image-size", default=None)
    parser.add_argument("--dry-run", action="store_true", help="API çağrısı yapmadan prompt ve ayarları yazdırır")
    args = parser.parse_args()

    config = load_config(args.config)
    diffusion_cfg = config.get("diffusion", {})
    openrouter_cfg = diffusion_cfg.get("openrouter", {})
    paths = config.get("paths", {})

    outputs_dir = openrouter_cfg.get("outputs_dir")
    if not outputs_dir:
        outputs_dir = str(Path(paths.get("outputs_dir", "./outputs")) / "diffusion" / "openrouter_test")

    model = args.model or openrouter_cfg.get("model", "black-forest-labs/flux.2-pro")
    aspect_ratio = args.aspect_ratio or openrouter_cfg.get("aspect_ratio", "1:1")
    image_size = args.image_size or openrouter_cfg.get("image_size", "1K")
    modalities = openrouter_cfg.get("modalities", ["image"])

    print("=" * 80)
    print("OpenRouter diffusion / image generation testi")
    print("Model:", model)
    print("Modalities:", modalities)
    print("Aspect ratio:", aspect_ratio)
    print("Image size:", image_size)
    print("Output dir:", outputs_dir)
    print("Filename:", args.filename)
    print("API env:", openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"))
    print("=" * 80)
    print("PROMPT")
    print("=" * 80)
    print(EXPONENTIAL_QUESTION_VISUAL_PROMPT)

    if args.dry_run:
        print("\nDry-run seçildi; API çağrısı yapılmadı.")
        return

    generator = OpenRouterImageGenerator(
        api_key_env=openrouter_cfg.get("api_key_env", "OPENROUTER_API_KEY"),
        model=model,
        outputs_dir=outputs_dir,
        endpoint=openrouter_cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions"),
        modalities=modalities,
        aspect_ratio=aspect_ratio,
        image_size=image_size,
        timeout_seconds=int(openrouter_cfg.get("timeout_seconds", 180)),
        http_referer=openrouter_cfg.get("http_referer") or None,
        app_title=openrouter_cfg.get("app_title", "Math Question Visual Generator"),
        extra_body=openrouter_cfg.get("extra_body", {}),
    )

    image_path = generator.generate(
        prompt=EXPONENTIAL_QUESTION_VISUAL_PROMPT,
        filename=args.filename,
        negative_prompt=diffusion_cfg.get("negative_prompt"),
        seed=diffusion_cfg.get("seed"),
    )

    print("\n" + "=" * 80)
    print("Görsel üretildi")
    print("Dosya:", image_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
