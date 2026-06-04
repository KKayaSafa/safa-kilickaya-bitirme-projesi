import os
from huggingface_hub import snapshot_download, login


MODEL_ID = "stabilityai/sdxl-turbo"
LOCAL_DIR = r"D:\models\diffusion\sdxl-turbo"


def main():
    token = os.getenv("HF_TOKEN")

    if token:
        print("HF_TOKEN bulundu, Hugging Face login yapılıyor...")
        login(token=token, add_to_git_credential=False)
    else:
        print("HF_TOKEN bulunamadı.")
        print("Gerekirse PowerShell'de şunu ayarla:")
        print('$env:HF_TOKEN="hf_..."')

    print("=" * 80)
    print("Model indiriliyor")
    print("Model:", MODEL_ID)
    print("Hedef klasör:", LOCAL_DIR)
    print("=" * 80)

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=LOCAL_DIR,
        token=token,
    )

    print("=" * 80)
    print("İndirme tamamlandı.")
    print("Model klasörü:", LOCAL_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()