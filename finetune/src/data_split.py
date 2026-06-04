import json
import random

# Veriyi yükle (JSONL formatı: her satırda bir JSON objesi)
with open(r"C:\\Users\\Truva\Desktop\\finalProject\\Fine-tune\\fine_tune_data_merged.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]

# Veriyi karıştır
random.shuffle(data)

# %80 Train, %20 Val ayrımı
split_index = int(len(data) * 0.9)
train_data = data[:split_index]
val_data = data[split_index:]

# Dosyaları jsonl formatında kaydet
with open("train.jsonl", "w", encoding="utf-8") as f:
    for item in train_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

with open("val.jsonl", "w", encoding="utf-8") as f:
    for item in val_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Bölme tamamlandı! Train: {len(train_data)}, Validation: {len(val_data)}")