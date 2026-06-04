import json
import os
import glob

def convert_multiple_to_jsonl(input_folder, output_file):
    # 'data' klasöründeki tüm .json dosyalarının yollarını bul
    search_pattern = os.path.join(input_folder, "*.json")
    json_files = glob.glob(search_pattern)
    
    if not json_files:
        print(f"Uyarı: '{input_folder}' klasöründe hiç JSON dosyası bulunamadı.")
        return

    toplam_soru = 0

    # Çıktı dosyasını yazma ('w') modunda aç (tek dosya)
    with open(output_file, 'w', encoding='utf-8') as f_out:
        
        # Bulunan her bir JSON dosyasını sırayla işle
        for file_path in json_files:
            print(f"İşleniyor: {file_path}")
            
            with open(file_path, 'r', encoding='utf-8') as f_in:
                try:
                    data = json.load(f_in)
                except json.JSONDecodeError:
                    print(f"Hata: {file_path} okunamadı, JSON formatı hatalı olabilir. Atlanıyor.")
                    continue
            
            for item in data:
                # Seçenekleri metin haline getir
                options_text = ""
                for key, value in item.get('secenekler', {}).items():
                    options_text += f"{key}) {value}\n"

                # Assistant mesajını oluştur
                assistant_content = (
                    f"Soru: {item.get('soru', '')}\n\n"
                    f"{options_text.strip()}\n\n"
                    f"Doğru Cevap: {item.get('dogru_cevap', '')}\n\n"
                    f"Çözüm:\n{item.get('cozum', '')}"
                )

                # JSONL yapısını kur
                jsonl_entry = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "Sen bir Türk matematik öğretmenisin. Verilen konuda çoktan seçmeli soru üret."
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Ders: {item.get('ders', '')}\n"
                                f"Sınıf: {item.get('sinif', '')}\n"
                                f"Konu: {item.get('konu', '')}\n"
                                f"Alt Konu: {item.get('alt_konu', '')}\n"
                                f"Zorluk: {item.get('zorluk', '')}\n\n"
                                f"Bu parametreler için bir çoktan seçmeli soru üret."
                            )
                        },
                        {
                            "role": "assistant",
                            "content": assistant_content
                        }
                    ]
                }

                # Her satırı JSONL dosyasına yazdır
                f_out.write(json.dumps(jsonl_entry, ensure_ascii=False) + '\n')
                toplam_soru += 1

    print(f"\nİşlem tamamlandı! {len(json_files)} dosyadan toplam {toplam_soru} soru başarıyla '{output_file}' dosyasında birleştirildi.")

# Kullanım:
# Çalıştığın dizinde 'data' adında bir klasör olduğundan emin ol.
convert_multiple_to_jsonl('./data', 'fine_tune_data_merged.jsonl')