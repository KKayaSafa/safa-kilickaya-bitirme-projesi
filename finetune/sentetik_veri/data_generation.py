import requests
import json
import time
import re
import uuid

# Buraya kendi Grok API anahtarınızı yapıştırın
API_KEY = "API_KEY"

# Grok (xAI) API uç noktası
URL = "https://api.xai.com/v1/chat/completions"

def generate_prompt(num_questions=20, batch_num=1):
    return f"""
Sen bir matematik öğretmeni ve veri seti üreticisisin.
Bana 9. Sınıf Üslü Sayılar konusunda tam {num_questions} adet tamamen özgün, farklı zorluk seviyelerinde çoktan seçmeli soru üret.

Kurallar:
- Sorular birbirinden farklı ve mantıklı olsun.
- Soruların tamamı üslü sayılar konusuna göre hazırlanıcak sadece alt konular farklı olcak
- Konular dengeli dağılsın: Pozitif üsler, Negatif üsler, Sıfırıncı kuvvet, Parantezli ifadeler, Üs kuralları, Karışık işlemler.
- Zorluk dağılımı: %40 kolay, %40 orta, %20 zor.
- SADECE JSON formatında bir dizi (array) döndür. JSON bloğu dışında hiçbir açıklama, selamlama veya metin yazma.
- Üreteceğin JSON formatı AŞAĞIDAKİ ÖRNEKLE BİREBİR AYNI OLMALIDIR.

Örnek Format:
[
  {{
    "id": "batch_{batch_num:03d}_001",
    "source": "synthetic_grok",
    "ders": "Matematik",
    "sinif": "9",
    "konu": "Üslü Sayılar",
    "alt_konu": "Negatif Üsler",
    "zorluk": "kolay",
    "soru": "5^-2 ifadesinin değeri kaçtır?",
    "secenekler": {{
      "A": "-25",
      "B": "-10",
      "C": "1/25",
      "D": "1/10",
      "E": "25"
    }},
    "dogru_cevap": "C",
    "cozum": "Negatif üs, sayının çarpmaya göre tersini alır. Bu yüzden 5^-2 = 1/(5^2) = 1/25'tir."
  }}
]
"""

def call_grok(prompt):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "grok-2-latest", # veya grok-beta
        "messages": [
            {
                "role": "system",
                "content": "Sen sadece geçerli bir JSON dizisi (array) üreten bir asistansın. Çıktında JSON dışında hiçbir metin olmamalı."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7,
        "max_tokens": 8000
    }

    try:
        response = requests.post(URL, headers=headers, json=data)
        
        if response.status_code != 200:
            print(f"API Hatası ({response.status_code}):", response.text)
            return None

        result = response.json()
        print(response.content) 
    
    except Exception as e:
        print(e)
        return None

def extract_json_payload(raw_text):
    if not raw_text:
        return None

    cleaned = raw_text.strip()

    # Markdown kod bloklarını temizle (```json ... ```)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Önce doğrudan parse etmeyi dene
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Olmazsa metnin içindeki ilk köşeli parantez bloğunu bul
    start_array = cleaned.find("[")
    end_array = cleaned.rfind("]")
    if start_array != -1 and end_array != -1 and end_array > start_array:
        candidate = cleaned[start_array:end_array + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None

def save_jsonl(data, filename="grok_dataset.jsonl"):
    parsed = extract_json_payload(data)
    if parsed is None:
        print("JSON ayrıştırma hatası. Model düzgün JSON üretmedi.")
        return 0

    if isinstance(parsed, dict):
        parsed = [parsed]

    if not isinstance(parsed, list):
        print("JSON parse hatası: Beklenen format liste (array) idi.")
        return 0

    written_count = 0

    with open(filename, "a", encoding="utf-8") as f:
        for item in parsed:
            if isinstance(item, dict):
                # Her ihtimale karşı benzersiz bir ID ataması yapalım (eğer model ID'leri karıştırırsa)
                if "id" not in item or item["id"].endswith("_001"):
                     item["id"] = f"grok_{uuid.uuid4().hex[:8]}"
                     
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                written_count += 1

    return written_count

def main():
    TOTAL_QUESTIONS = 2000
    QUESTIONS_PER_REQUEST = 20
    REQUESTS = TOTAL_QUESTIONS // QUESTIONS_PER_REQUEST

    print(f"Toplam {TOTAL_QUESTIONS} soru için {REQUESTS} adet istek atılacak...\n")

    for i in range(REQUESTS):
        print(f"İstek {i+1}/{REQUESTS} gönderiliyor...")

        prompt = generate_prompt(num_questions=QUESTIONS_PER_REQUEST, batch_num=i+1)
        output = call_grok(prompt)

        if output:
            saved_count = save_jsonl(output)
            if saved_count > 0:
                print(f"--> Başarılı: {saved_count} soru kaydedildi.")
            else:
                print("--> Kaydetme başarısız oldu (JSON formatı bozuk olabilir).")
                print("Gelen Yanıt:", output[:200], "...") # Hata ayıklama için ilk 200 karakteri yazdır
        


        # API limitlerine (Rate Limit) takılmamak için bekleme süresi
        time.sleep(3)

    print("\nİşlem tamamlandı! Veriler grok_dataset.jsonl dosyasına kaydedildi.")

if __name__ == "__main__":
    main()