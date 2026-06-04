import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


# ============================================================
# MODEL YOLLARI
# ============================================================

BASE_MODEL_DIR = r"D:\models\models\gemma-3-12b-it"

ADAPTER_DIR = r"C:\Users\Truva\Desktop\finalProject\Fine-tune\results\gemma-3-12b-it-lora"


# ============================================================
# TEST GİRDİLERİ
# ============================================================

DERS = "Matematik"
SINIF = "9"
KONU = "Üslü Sayılar"
ALT_KONU = "Üslü Sayıların Tanımı ve Gösterimi"
ZORLUK = "kolay"
SORU_SAYISI = 5
SIK_SAYISI = 4


SYSTEM_PROMPT = (
    "Sen bir Türk matematik öğretmenisin. "
    "Verilen ders, sınıf, konu, alt konu, zorluk, soru sayısı ve şık sayısına göre "
    "çoktan seçmeli test soruları üret. "
    "Her soru için soru metni, şıklar, doğru cevap ve kısa çözüm ver. "
    "Cevapların açık, hatasız ve öğrenci seviyesine uygun olsun."
)


USER_PROMPT = f"""
Ders: {DERS}
Sınıf: {SINIF}
Konu: {KONU}
Alt Konu: {ALT_KONU}
Zorluk: {ZORLUK}
Soru Sayısı: {SORU_SAYISI}
Şık Sayısı: {SIK_SAYISI}

Bu parametrelere göre {SORU_SAYISI} adet, {SIK_SAYISI} şıklı çoktan seçmeli soru üret.

Format:
1. Soru:
A)
B)
C)
D)

Doğru Cevap:
Çözüm:

Kurallar:
- Sadece istenen sayıda soru üret.
- Her soruda tam olarak {SIK_SAYISI} şık olsun.
- Şıklar A, B, C, D şeklinde olsun.
- Her soru için yalnızca bir doğru cevap olsun.
- Çözüm kısa ama anlaşılır olsun.
""".strip()


# ============================================================
# MODEL YÜKLEME
# ============================================================

def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model.eval()
    return model


def load_finetuned_model():
    base_model = load_base_model()

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_DIR,
    )

    model.eval()
    return model


# ============================================================
# ÜRETİM
# ============================================================

def build_prompt(tokenizer):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": USER_PROMPT,
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    return prompt


def generate_answer(model, tokenizer, prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        return_token_type_ids=False,
    )

    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1800,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Prompt'u çıktının başından temizlemeye çalışır.
    if USER_PROMPT in full_text:
        answer = full_text.split(USER_PROMPT, 1)[-1].strip()
    else:
        answer = full_text.strip()

    return answer


def print_section(title, content):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(content)
    print("=" * 100 + "\n")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA görünmüyor. GPU aktif değil.")

    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = load_tokenizer()
    prompt = build_prompt(tokenizer)

    print_section("TEST PROMPT", USER_PROMPT)

    print("Saf base model yükleniyor...")
    base_model = load_base_model()
    base_answer = generate_answer(base_model, tokenizer, prompt)

    print_section("FINE TUNE OLMADAN / SAF MODEL CEVABI", base_answer)

    del base_model
    torch.cuda.empty_cache()

    print("Fine-tune LoRA adapter modeli yükleniyor...")
    finetuned_model = load_finetuned_model()
    finetuned_answer = generate_answer(finetuned_model, tokenizer, prompt)

    print_section("FINE TUNE EDİLMİŞ MODEL CEVABI", finetuned_answer)


if __name__ == "__main__":
    main()