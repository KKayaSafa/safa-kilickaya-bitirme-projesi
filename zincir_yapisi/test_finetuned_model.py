import argparse
import yaml
import torch

from src.finetuned_model import FineTunedGemmaGenerator


def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    print("=" * 80)
    print("Fine-tuned Gemma test başlıyor")
    print("=" * 80)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("UYARI: CUDA görünmüyor, CPU ile çok yavaş çalışabilir.")

    generator = FineTunedGemmaGenerator(
        base_model_dir=config["paths"]["base_model_dir"],
        adapter_dir=config["paths"]["adapter_dir"],
        system_prompt=config["generator"]["system_prompt"],
        load_in_4bit=config["generator"].get("load_in_4bit", True),
        max_new_tokens=config["generator"].get("max_new_tokens", 1800),
        temperature=config["generator"].get("temperature", 0.7),
        top_p=config["generator"].get("top_p", 0.9),
        repetition_penalty=config["generator"].get("repetition_penalty", 1.05),
        attn_implementation=config["generator"].get("attn_implementation", "eager"),
    )

    user_request = """
Ders: Matematik
Sınıf: 9
Konu: Üslü Sayılar
Alt Konu: Üslü Sayıların Tanımı ve Gösterimi
Zorluk: kolay
Soru Sayısı: 3
Şık Sayısı: 4

Bu parametrelere göre 3 adet 4 şıklı çoktan seçmeli soru üret.
Her soru için doğru cevap, çözüm ve zorluk gerekçesi yaz.
""".strip()

    rag_context = """
Üslü sayılar, bir sayının kendisiyle tekrarlı çarpımını kısa biçimde gösterir.
a^n ifadesinde a taban, n üst veya kuvvet olarak adlandırılır.
Örneğin 2^3 = 2 x 2 x 2 = 8.
Kolay seviyedeki sorular genellikle doğrudan üslü ifadenin değerini bulmaya yöneliktir.
""".strip()

    print("\n" + "=" * 80)
    print("KULLANICI İSTEĞİ")
    print("=" * 80)
    print(user_request)

    print("\n" + "=" * 80)
    print("RAG BAĞLAMI")
    print("=" * 80)
    print(rag_context)

    output = generator.generate(
        user_request=user_request,
        rag_context=rag_context,
    )

    print("\n" + "=" * 80)
    print("FINE-TUNED MODEL ÇIKTISI")
    print("=" * 80)
    print(output)


if __name__ == "__main__":
    main()