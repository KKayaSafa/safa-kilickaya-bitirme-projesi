import os
from huggingface_hub import snapshot_download


BASE_DIR = r"D:\models"
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODELS = [
    "google/gemma-3-12b-it"
    #"Qwen/Qwen3-14B",
    #"mistralai/Mistral-Nemo-Instruct-2407",
    #"mistralai/Ministral-3-8B-Instruct-2512"
]


def safe_model_folder_name(model_id: str) -> str:
    return model_id.split("/")[-1]


def download_model(model_id: str):
    folder_name = safe_model_folder_name(model_id)
    local_model_dir = os.path.join(MODELS_DIR, folder_name)

    print("=" * 100)
    print("Model ID:", model_id)
    print("Hedef klasör:", local_model_dir)

    config_path = os.path.join(local_model_dir, "config.json")

    if os.path.exists(config_path):
        print("Model zaten mevcut görünüyor, tekrar indirilmiyor.")
        return

    os.makedirs(local_model_dir, exist_ok=True)

    print("Model indiriliyor...")

    snapshot_download(
        repo_id=model_id,
        local_dir=local_model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    print("Model indirildi:", local_model_dir)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Models klasörü:", MODELS_DIR)

    for model_id in MODELS:
        try:
            download_model(model_id)
        except Exception as e:
            print("=" * 100)
            print("HATA oluştu.")
            print("Model:", model_id)
            print("Hata:", repr(e))
            print(
                "Bu model gated olabilir veya Hugging Face login/erişim izni gerekebilir."
            )

    print("=" * 100)
    print("İndirme işlemi tamamlandı.")


if __name__ == "__main__":
    main()