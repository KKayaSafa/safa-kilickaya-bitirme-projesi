# RAPTOR RAG + Fine-tuned Gemma 3 Matematik Soru Üretici

Bu proje, Türkçe matematik soru üretimi için hazırlanmış zincirleme bir AI sistemidir.

```text
Markdown/TXT veri → RAPTOR RAG index → Fine-tuned Gemma 3 soru üretimi
→ Görsel içerikli sorular için modelden Görsel Promptu alma
→ Tek Judge modeli → Opsiyonel Diffusion / Text-to-Image → Opsiyonel VLM Judge → Streamlit GUI
```

Bu sürümde görsel üretim halkası `config.yaml` üzerinden seçilebilir hale getirilmiştir. Görsel üretimi ister lokal Diffusers modeliyle, ister OpenRouter API üzerinden image-output destekleyen bir modelle çalıştırılabilir.

Ayrıca toplam soru sayısından bağımsız olarak kaç sorunun görsel içerikli olacağı da ayarlanabilir. Görsel içerikli sorular için kullanılacak text-to-image promptları artık diffusion kodu tarafından otomatik uydurulmaz; soru üreten fine-tuned modelden doğrudan istenir.

---

## 1. Klasörler

```text
math_rag_ft_project/
├── config.yaml                       # Tüm yollar, model ve backend ayarları
├── build_rag_md.py                   # .md/.txt verilerden RAPTOR + FAISS index oluşturur
├── test_finetuned_model.py           # Sadece fine-tuned Gemma 3 inference testi
├── run_chain_once.py                 # RAG + fine-tuned model + judge tek seferlik CLI test
├── test_diffusion.py                 # Lokal diffusion test dosyası
├── test_diffusion_turbo.py           # Lokal SDXL Turbo test dosyası
├── test_sdxl_turbo.py                # Lokal SDXL Turbo kısa test dosyası
├── test_openrouter_diffusion.py      # OpenRouter image generation test dosyası
├── app.py                            # Streamlit arayüz
├── requirements.txt
├── data/md/                          # RAG için .md/.txt dosyaları
├── outputs/diffusion/                # Üretilen görseller
├── experiments/                      # Her pipeline çalıştırmasının JSON/CSV/HTML çıktıları
├── storage/faiss_math/               # FAISS index ve doküman metadata çıktıları
└── src/
    ├── diffusion.py                  # Local ve OpenRouter görsel üretim backendleri
    ├── build_pipeline.py             # Zinciri config'e göre kurar
    ├── experiment_logger.py          # Deney kaydı, CSV/JSON ve soru sayfası export yardımcıları
    ├── judge.py                      # Ağırlıklı metriklerle Gemini Judge
    └── question_pipeline.py          # Soru üretimi + judge + görsel üretim zinciri
```

---

## 2. Kurulum

Windows PowerShell örneği:

```powershell
cd C:\Users\Truva\Desktop\finalProject\math_rag_ft_project
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Linux/macOS örneği:

```bash
cd /path/to/math_rag_ft_project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CUDA/PyTorch tarafında kullandığın ekran kartına ve CUDA sürümüne uygun PyTorch kurulmuş olmalıdır. Lokal diffusion kullanacaksan `torch`, `diffusers` ve ilgili model dosyaları yerelde hazır olmalıdır.

---

## 3. `config.yaml` düzenleme

Önce temel path ayarlarını kendi makinenle eşleştir:

```yaml
paths:
  source_docs_dir: "./data/md"
  faiss_dir: "./storage/faiss_math"
  base_model_dir: "D:/models/models/gemma-3-12b-it"
  adapter_dir: "C:/Users/Truva/Desktop/finalProject/Fine-tune/results/gemma-3-12b-it-lora"
  diffusion_model_dir: "D:/models/diffusion/Qwen-Image-2512"
  outputs_dir: "./outputs"
```

RAG verilerini `data/md` içine `.md` veya `.txt` olarak koy.

---

## 4. RAPTOR RAG index oluşturma

```powershell
python build_rag_md.py --config config.yaml
```

Bu işlem şu dosyaları/klasörleri üretir:

```text
storage/faiss_math/index.faiss
storage/faiss_math/docs.pkl
```

---

## 5. Fine-tuned model tek başına test

```powershell
python test_finetuned_model.py --config config.yaml
```

---

## 6. Tam zinciri CLI ile test

```powershell
python run_chain_once.py --config config.yaml
```

Görsel içerikli soru sayısını CLI üzerinden geçici olarak değiştirmek için:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2
```

Gerçek görsel üretimini de CLI'da başlatmak için:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2 --generate-visual
```

Judge için Gemini API kullanacaksan API key'i ortam değişkeni olarak vermelisin:

```powershell
$env:GEMINI_API_KEY="AIza..."
```

Judge istemiyorsan `config.yaml` içinde kapatabilirsin:

```yaml
judge:
  enabled: false
```

---

## 7. Streamlit GUI

```powershell
streamlit run app.py -- --config config.yaml
```

---


## 8. Görsel içerikli soru sayısı

Toplam soru sayısı eskisi gibi ayarlanabilir. Buna ek olarak, üretilen soruların kaç tanesinin görsel içerikli olacağını `config.yaml` içinden belirleyebilirsin.

```yaml
visual_questions:
  default_count: 2
  force_first_n: true
  default_generate_images: false
```

Alanların anlamı:

```text
default_count
  Soru üretici modelden kaç sorunun görsel içerikli olmasını isteyeceğini belirler.
  Örneğin toplam 5 soru ve default_count: 2 ise modelden 5 sorunun 2 tanesini görsel içerikli üretmesi istenir.

force_first_n
  true ise modelden ilk N soruyu görsel içerikli üretmesi istenir.
  Bu seçenek parser'ın `Görsel Promptu` alanlarını daha kararlı yakalamasını sağlar.

default_generate_images
  false ise model sadece görsel promptlarını üretir; gerçek görsel üretimi Streamlit arayüzündeki kutucukla başlatılır.
  true ise Streamlit çalıştırmasında bulunan görsel promptları otomatik olarak diffusion/openrouter backend'e gönderilir.
```

Streamlit başlangıç değeri için ayrıca şu alan da bulunur:

```yaml
streamlit:
  default_question_count: 5
  default_visual_question_count: 2
```

Örnek: 10 soru üretip bunlardan 4 tanesinin görsel içerikli olmasını istemek için:

```yaml
streamlit:
  default_question_count: 10
  default_visual_question_count: 4

visual_questions:
  default_count: 4
  force_first_n: true
```

Streamlit arayüzünde de şu iki alan görünür:

```text
Soru Sayısı
Görsel İçerikli Soru Sayısı
```

`Görsel İçerikli Soru Sayısı`, toplam soru sayısından büyük seçilemez. Kod tarafında bu değer otomatik olarak güvenli aralığa alınır.

---

## 9. Soru üretici modelden görsel promptu isteme

Yeni akışta görsel promptu diffusion katmanında genel bir şablondan üretilmez. Soru üretici modelden her görsel soru için ayrıca istenir.

Modelden beklenen format şudur:

```text
Soru 1:
Görsel: Evet
Görsel Promptu: 9. sınıf üslü sayılar konusuna uygun, ...
Soru Metni:
...
A) ...
B) ...
C) ...
D) ...

Doğru Cevap:
...

Çözüm:
...

Zorluk Gerekçesi:
...
```

Görsel gerektirmeyen sorularda ise:

```text
Görsel: Hayır
Görsel Promptu: Yok
```

Pipeline, model çıktısındaki `Görsel Promptu:` alanlarını parse eder. Diffusion veya OpenRouter ile gerçek görsel üretimi açıksa her prompt için ayrı görsel üretir.

Üretilen görseller varsayılan olarak şu şablonla kaydedilir:

```yaml
diffusion:
  filename_template: "math_visual_q{question_number}.png"
```

Örnek çıktılar:

```text
outputs/math_visual_q1.png
outputs/math_visual_q2.png
```

---

## 10. Görsel üretim halkası

Görsel üretim `diffusion` bloğundan yönetilir. Bu halka soru üretim zincirinin sadece görsel üretim aşamasında kullanılır; RAG, Gemma soru üretimi ve judge adımlarının yerine geçmez.

```yaml
diffusion:
  enabled: true
  backend: "local_diffusers"
```

`backend` alanı iki şekilde kullanılabilir:

```yaml
backend: "local_diffusers"
```

veya:

```yaml
backend: "openrouter"
```

`enabled: false` yapılırsa görsel üretim halkası tamamen devre dışı kalır.

---

## 9. Lokal Diffusers ile görsel üretim

Lokal diffusion kullanmak için:

```yaml
diffusion:
  enabled: true
  backend: "local_diffusers"

paths:
  diffusion_model_dir: "D:/models/diffusion/Qwen-Image-2512"
```

Alternatif olarak lokal model yolu doğrudan `diffusion.local.model_dir` altında da verilebilir:

```yaml
diffusion:
  local:
    model_dir: "D:/models/diffusion/Qwen-Image-2512"
    local_files_only: true
    enable_attention_slicing: true
```

Lokal backend şu ortak üretim ayarlarını kullanır:

```yaml
diffusion:
  width: 1024
  height: 1024
  num_inference_steps: 30
  guidance_scale: 7.0
  torch_dtype: "bfloat16"
  seed: 42
  filename: "math_visual.png"
```

Lokal test dosyalarından birini çalıştırabilirsin:

```powershell
python test_diffusion.py --config config.yaml
```

veya:

```powershell
python test_diffusion_turbo.py --config config.yaml
```

---

## 10. OpenRouter API ile görsel üretim

OpenRouter kullanmak için `config.yaml` içinde backend'i `openrouter` yap:

```yaml
diffusion:
  enabled: true
  backend: "openrouter"

  openrouter:
    api_key_env: "OPENROUTER_API_KEY"
    model: "black-forest-labs/flux.2-pro"
    endpoint: "https://openrouter.ai/api/v1/chat/completions"
    modalities: ["image"]
    aspect_ratio: "1:1"
    image_size: "1K"
    timeout_seconds: 180
    http_referer: ""
    app_title: "Math Question Visual Generator"
```

OpenRouter image generation, OpenAI tarzı `/images/generations` endpoint'i yerine `/api/v1/chat/completions` endpoint'i ve `modalities` alanı ile çalışır. Bu nedenle image-output destekleyen bir model seçmen gerekir.

Flux benzeri sadece görsel üreten modeller için genellikle şu ayar uygundur:

```yaml
modalities: ["image"]
```

Hem metin hem görsel dönebilen bazı modellerde şu ayar gerekebilir:

```yaml
modalities: ["image", "text"]
```

OpenRouter'daki model listesi ve image generation dokümanı üzerinden kullandığın modelin güncel yeteneklerini kontrol et:

```text
https://openrouter.ai/docs/guides/overview/multimodal/image-generation
https://openrouter.ai/collections/image-models
```

---

## 11. OpenRouter API key nasıl aktif edilir?

API key'i doğrudan `config.yaml` içine yazma. Güvenli kullanım için ortam değişkeni olarak tanımla. Projede varsayılan ortam değişkeni adı şudur:

```text
OPENROUTER_API_KEY
```

### 11.1. OpenRouter API key oluşturma

1. OpenRouter hesabına giriş yap.
2. Dashboard / Settings bölümünden API Keys sayfasına git.
3. Yeni bir API key oluştur.
4. Key'i kopyala.
5. Aşağıdaki komutlardan işletim sistemine uygun olanıyla ortam değişkeni olarak tanımla.

### 11.2. Windows PowerShell - sadece mevcut terminal oturumu

Bu yöntem hızlı test için uygundur. Terminali kapatınca değişken silinir.

```powershell
$env:OPENROUTER_API_KEY="sk-or-..."
```

Kontrol etmek için:

```powershell
echo $env:OPENROUTER_API_KEY
```

Sonra OpenRouter testini çalıştır:

```powershell
python test_openrouter_diffusion.py --config config.yaml
```

### 11.3. Windows PowerShell - kalıcı ortam değişkeni

Bu yöntem API key'i kullanıcı ortam değişkenlerine yazar. Yeni terminal açtıktan sonra aktif olur.

```powershell
setx OPENROUTER_API_KEY "sk-or-..."
```

Ardından PowerShell penceresini kapatıp yeniden aç ve kontrol et:

```powershell
echo $env:OPENROUTER_API_KEY
```

### 11.4. Linux/macOS - sadece mevcut terminal oturumu

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

Kontrol etmek için:

```bash
echo $OPENROUTER_API_KEY
```

### 11.5. Linux/macOS - kalıcı kullanım

Bash kullanıyorsan `~/.bashrc`, Zsh kullanıyorsan `~/.zshrc` dosyana ekle:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

Sonra terminali yeniden aç veya şu komutu çalıştır:

```bash
source ~/.bashrc
```

Zsh için:

```bash
source ~/.zshrc
```

---

## 12. OpenRouter test dosyası

Bu sürümde üslü sayılar konusuna uygun bir OpenRouter test dosyası eklendi:

```text
test_openrouter_diffusion.py
```

API çağrısı yapmadan prompt ve ayarları kontrol etmek için:

```powershell
python test_openrouter_diffusion.py --config config.yaml --dry-run
```

Gerçek görsel üretimi yapmak için:

```powershell
python test_openrouter_diffusion.py --config config.yaml
```

Farklı bir OpenRouter modelini geçici olarak denemek için:

```powershell
python test_openrouter_diffusion.py --config config.yaml --model "black-forest-labs/flux.2-pro"
```

Aspect ratio veya image size değiştirmek için:

```powershell
python test_openrouter_diffusion.py --config config.yaml --aspect-ratio "1:1" --image-size "1K"
```

Başarılı çalışırsa görsel şu klasöre kaydedilir:

```text
outputs/diffusion/openrouter_test/
```

Varsayılan dosya adı:

```text
openrouter_uslu_sayilar_test.png
```

---

## 13. Soru üretim zincirinde OpenRouter görsel üretimi

Tam zincirde OpenRouter görsel üretimi kullanmak için minimum ayar:

```yaml
diffusion:
  enabled: true
  backend: "openrouter"
  openrouter:
    api_key_env: "OPENROUTER_API_KEY"
    model: "black-forest-labs/flux.2-pro"
    modalities: ["image"]
```

Daha sonra normal zinciri görsel üretimle çalıştır:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2 --generate-visual
```

Sadece görsel promptlarını üretip gerçek görsel üretimini başlatmadan test etmek için:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2
```

veya arayüzü aç:

```powershell
streamlit run app.py -- --config config.yaml
```

Soru üretici modelin çıktısındaki `Görsel Promptu:` alanları parse edilir ve her görsel içerikli soru için OpenRouter'a ayrı image generation çağrısı yapılır. Böylece OpenRouter yalnızca zincirin görsel üretim halkasında kullanılır; soru metni üretimi yine fine-tuned Gemma tarafında kalır.

---

## 14. Troubleshooting

### `OPENROUTER_API_KEY bulunamadı` hatası

API key ortam değişkeni tanımlanmamış demektir.

PowerShell için:

```powershell
$env:OPENROUTER_API_KEY="sk-or-..."
```

Linux/macOS için:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

### OpenRouter cevabında görsel bulunamadı

Muhtemel nedenler:

- Seçilen model image-output desteklemiyor olabilir.
- `modalities` değeri modele uygun olmayabilir.
- Model sadece metin cevabı dönmüş olabilir.
- OpenRouter kredin veya model erişimin yetersiz olabilir.

Çözüm olarak OpenRouter image model listesinden image generation destekleyen bir model seç ve `modalities` ayarını kontrol et.

### 401 / 403 hatası

Muhtemel nedenler:

- API key yanlış veya eksik olabilir.
- API key environment variable olarak doğru terminalde aktif değildir.
- OpenRouter hesabında ilgili modele erişim veya kredi olmayabilir.

### Lokal diffusion CUDA hatası

Muhtemel nedenler:

- CUDA destekli PyTorch kurulu değildir.
- Model VRAM için fazla büyüktür.
- `torch_dtype`, `width`, `height` veya `num_inference_steps` çok yüksek olabilir.

Daha küçük çözünürlük ve daha düşük adım sayısı deneyebilirsin:

```yaml
diffusion:
  width: 768
  height: 768
  num_inference_steps: 20
```

---

## 15. Notlar

- Ollama'ya indirilen `gemma3:12b` modeli fine-tune inference için kullanılmaz. Fine-tune inference tarafında Hugging Face `base_model_dir` + LoRA `adapter_dir` kullanılır.
- Ollama burada sadece RAPTOR özetleme LLM'i veya judge alternatifi olarak kullanılabilir.
- `diffusion.enabled: false` yapılırsa hem lokal hem API görsel üretimi devre dışı kalır.
- `diffusion.backend: "local_diffusers"` lokal Diffusers modelini kullanır.
- `diffusion.backend: "openrouter"` OpenRouter API üzerinden text-to-image/image-output modelini kullanır.
- API key'leri `config.yaml` içine yazma; ortam değişkeni olarak sakla.

---

## 16. Experiment kayıtları ve indirilebilir soru sayfası

Bu sürümde her pipeline çalıştırmasından sonra otomatik olarak bir deney klasörü oluşturulur. Ayar `config.yaml` içinden yapılır:

```yaml
experiments:
  enabled: true
  output_dir: "./experiments"
  question_page_title: "Matematik Soru Sayfası"
```

Her çalıştırmada şu formatta timestamp'li klasör açılır:

```text
experiments/YYYYmmdd_HHMMSS/
```

Örnek içerik:

```text
experiments/20260526_143012/
├── experiment.json       # Pipeline girdileri, RAG çıktısı, üretilen soru, judge sonucu, görsel promptları
├── summary.csv           # Süreler, judge final skoru ve metrik skorları
├── questions.csv         # Soru bazlı tablo: soru no, görsel mi, doğru cevap, şıklar, görsel promptu
├── question_page.html    # İndirilebilir/yazdırılabilir soru sayfası
└── images/               # Üretilen görsellerin kopyaları
```

Streamlit arayüzünde pipeline tamamlandıktan sonra **İndirme / Deney** sekmesi görünür. Buradan şunları indirebilirsin:

```text
Soru sayfasını HTML indir
experiment.json indir
summary.csv indir
questions.csv indir
Tüm deney klasörünü ZIP indir
```

`question_page.html` tek başına açılabilir bir HTML dosyasıdır. Görseller üretilmişse HTML içine base64 olarak gömülür. Tarayıcıda açıp `Ctrl + P` ile PDF olarak da kaydedebilirsin.

CLI kullanımında da aynı deney klasörü otomatik oluşur:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2
```

Gerçek görsel üretimiyle:

```powershell
python run_chain_once.py --config config.yaml --question-count 5 --visual-question-count 2 --generate-visual
```

Çalışma sonunda terminalde deney klasörünün yolu yazdırılır.

---

## 17. Profesyonel Judge metrikleri ve ağırlıklı final skor

Judge artık tek bir genel puan yerine metrik bazlı değerlendirme yapar. `config.yaml` içindeki ağırlıklar:

```yaml
judge:
  metrics:
    mathematical_correctness: 0.30
    format_compliance: 0.15
    curriculum_alignment: 0.15
    difficulty_appropriateness: 0.10
    visual_requirement_compliance: 0.15
    solution_quality: 0.10
    language_clarity: 0.05
```

Metriklerin anlamı:

```text
mathematical_correctness
  Soru, seçenekler, doğru cevap ve çözüm matematiksel olarak doğru mu?

format_compliance
  İstenen soru sayısı, şık sayısı ve zorunlu çıktı formatı doğru mu?

curriculum_alignment
  Ders, sınıf, konu, alt konu ve RAG bağlamıyla uyumlu mu?

difficulty_appropriateness
  Soru istenen zorluk seviyesine uygun mu?

visual_requirement_compliance
  İstenen sayıda görsel soru var mı, görsel promptları doğru ve cevabı ele vermeyen yapıda mı?

solution_quality
  Çözüm doğru cevabı yeterli ve anlaşılır biçimde destekliyor mu?

language_clarity
  Türkçe anlatım açık, hatasız ve öğrenci seviyesine uygun mu?
```

Judge final skoru, bu metriklerin ağırlıklı ortalaması olarak hesaplanır. Ağırlıkların toplamı 1 olmak zorunda değildir; kod otomatik normalize eder.

`summary.csv` içinde şu alanlar yer alır:

```text
time_total_seconds
time_rag_seconds
time_generation_seconds
time_judge_seconds
time_diffusion_seconds
time_vlm_seconds
judge_final_score
judge_accepted
metric_mathematical_correctness_score
metric_format_compliance_score
...
```

Böylece deneyleri sonradan Excel, pandas veya başka bir analiz aracıyla karşılaştırabilirsin.

---

## Güncel Zincir Yapısı: Seçilebilir Judge, Görsel Üretim ve VLM Judge

Bu sürümde zincir şu şekilde çalışır:

1. **Soru üretimi:** Local fine-tuned Gemma/Gemini tabanlı 12B model.
2. **LLM Judge:** Gemini API veya OpenRouter API seçilebilir.
3. **Görsel üretimi:** OpenRouter API, local Diffusers veya ikisi birlikte seçilebilir.
4. **VLM Judge:** Gemini API veya OpenRouter API seçilebilir.

Tüm seçimler Streamlit arayüzündeki **Zincir Model Ayarları** bölümünden yapılabilir.

### 2. Adım: LLM Judge provider seçimi

Streamlit arayüzünde **2) LLM Judge** panelinden:

- `LLM Judge çalıştır`
- `Judge provider`: `gemini` veya `openrouter`
- provider'a göre model adı
- provider'a göre API environment variable adı

seçilebilir.

Gemini kullanacaksan:

```powershell
$env:GEMINI_API_KEY="AIza..."
```

OpenRouter kullanacaksan:

```powershell
$env:OPENROUTER_API_KEY="sk-or-..."
```

### 3. Adım: Görsel üretim backend seçimi

Önce soru üretim alanındaki **Görsel promptlarından gerçek görsel üret** kutucuğunu işaretle.

Sonra **3) Görsel Üretimi** panelinden en az bir backend seç:

- `OpenRouter API ile görsel üret`
- `Local Diffusers ile görsel üret`

İkisini birden seçersen, görsel gerektiren her soru için iki ayrı görsel üretilir:

```text
math_visual_q1_openrouter.png
math_visual_q1_local_diffusers.png
```

OpenRouter tarafında model, `modalities`, aspect ratio ve image size arayüzden değiştirilebilir.

Local Diffusers tarafında modeller varsayılan olarak şu klasörde aranır:

```text
D:/models/diffusion
```

Arayüzde bu klasör değiştirilebilir. Klasör içinde bulunan alt klasörler local model seçimi olarak listelenir. Klasör bulunamazsa doğrudan model path yazılabilir.

### 4. Adım: VLM Judge provider seçimi

Streamlit arayüzünde **4) VLM Judge** panelinden:

- `VLM Judge çalıştır`
- `VLM Judge provider`: `gemini` veya `openrouter`
- provider'a göre model adı
- provider'a göre API environment variable adı

seçilebilir.

OpenRouter VLM Judge, local dosyadaki görseli base64 data URL olarak OpenRouter chat completions isteğine ekler.

### Config karşılıkları

`config.yaml` içinde bu alanlar varsayılan değer olarak kullanılır; Streamlit seçimleri çalıştırma sırasında bunların üzerine geçici olarak yazılır.

```yaml
judge:
  enabled: true
  provider: gemini
  gemini:
    api_key_env: GEMINI_API_KEY
    model: gemini-3.5-flash
  openrouter:
    api_key_env: OPENROUTER_API_KEY
    model: google/gemini-3.5-flash

vlm_judge:
  enabled: true
  provider: gemini
  gemini:
    api_key_env: GEMINI_API_KEY
    model: gemini-3-flash-preview
  openrouter:
    api_key_env: OPENROUTER_API_KEY
    model: google/gemini-3.5-flash

diffusion:
  enabled: true
  selected_backends:
    - openrouter
  local:
    models_root: D:/models/diffusion
    model_dir: null
  openrouter:
    api_key_env: OPENROUTER_API_KEY
    model: black-forest-labs/flux.2-pro
    modalities: [image]
```

Streamlit'i çalıştırmak için:

```powershell
streamlit run app.py
```

## Yeni Çoklu Backend Zinciri

Bu sürümde zincirin dört ana adımı Streamlit arayüzünden seçilebilir hale getirildi:

1. **Soru üretici model**
   - `local_peft`: Yerel fine-tuned Gemma/Gemini 12B + LoRA modeli.
   - `openrouter`: OpenRouter üzerinden seçilebilir chat modeli.

2. **LLM Judge**
   - `gemini`: Google Gemini API.
   - `openrouter`: OpenRouter API.

3. **Görsel üretimi**
   Görsel içerikli her soru için aşağıdaki yöntemlerden en az biri seçilebilir. Birden fazla yöntem seçilirse aynı soru için birden fazla görsel üretilir ve her görsel ayrı kaydedilir.
   - `openrouter`: Doğrudan text-to-image OpenRouter image modeli.
   - `local_diffusers`: `D:/models/diffusion` altındaki yerel Diffusers modeli.
   - `openrouter_code`: OpenRouter modeli önce Python/matplotlib kodu veya SVG üretir; çıktı render edilerek PNG görsel oluşturulur.

4. **VLM Judge**
   - `gemini`: Google Gemini VLM.
   - `openrouter`: OpenRouter üzerinden VLM model.

### Streamlit ile kullanım

```powershell
streamlit run app.py
```

Arayüzde **Zincir Model Ayarları** bölümünden şunları değiştirebilirsin:

- 1) Soru Üretici: `Local Gemma/Gemini 12B` veya `OpenRouter API`
- 2) LLM Judge provider/model
- 3) Görsel üretimi yöntemleri
- 4) VLM Judge provider/model

Görsel üretimi açıkken, en az bir görsel üretim yöntemi seçilmelidir. Örneğin üç yöntem de seçilirse her görsel içerikli soru için şu tip çıktılar oluşabilir:

```text
math_visual_q1_openrouter.png
math_visual_q1_local_diffusers.png
math_visual_q1_openrouter_code.png
math_visual_q1_openrouter_code.py
```

`openrouter_code` backend'i, modelin ürettiği Python/matplotlib kodunu `.py`, SVG kaynağını `.svg` olarak saklar. Experiment klasöründe bu kodlar `codes/` altına kopyalanır.

### API key'ler

OpenRouter kullanılan adımlar için:

```powershell
$env:OPENROUTER_API_KEY="sk-or-..."
```

Gemini kullanılan adımlar için:

```powershell
$env:GEMINI_API_KEY="..."
```

Linux/macOS için:

```bash
export OPENROUTER_API_KEY="sk-or-..."
export GEMINI_API_KEY="..."
```

### Config karşılıkları

Soru üretici backend:

```yaml
generator:
  backend: local_peft   # veya openrouter
  openrouter:
    api_key_env: OPENROUTER_API_KEY
    model: google/gemini-3.5-flash
```

Görsel üretim yöntemleri:

```yaml
diffusion:
  selected_backends:
    - openrouter
    - local_diffusers
    - openrouter_code
```

Kod yazarak görsel üretimi:

```yaml
diffusion:
  openrouter_code:
    api_key_env: OPENROUTER_API_KEY
    model: google/gemini-3.5-flash
    execution_timeout_seconds: 30
```

Local diffusion model kökü:

```yaml
diffusion:
  local:
    models_root: D:/models/diffusion
```

Bu klasördeki alt model klasörleri Streamlit arayüzünde seçilebilir.

### VLM Judge ve çoklu görseller

Bir soru için birden fazla görsel üretildiğinde VLM Judge her görseli ayrı değerlendirir. Sonuçlar `visual_items[].images[].vlm_result` içinde saklanır. `questions.csv` dosyasında da backend bazlı skorlar şu alanlarla görünür:

```text
openrouter_vlm_score
local_diffusers_vlm_score
openrouter_code_vlm_score
```

## Backend'e Göre Ayrı Soru Üretici System Prompt

Bu sürümde 1. adım olan soru üretici model için local fine-tuned model ve OpenRouter API modeli ayrı system prompt kullanabilir.

`config.yaml` içinde geriye uyumluluk için eski alan korunur:

```yaml
generator:
  system_prompt: "..."
```

Yeni alanlar şunlardır:

```yaml
generator:
  local_system_prompt: |
    Local fine-tuned Gemma/Gemini 12B için kullanılacak system prompt.

  openrouter_system_prompt: |
    OpenRouter API ile soru üretirken kullanılacak daha ayrıntılı system prompt.

  local:
    system_prompt: |
      Local backend seçildiğinde öncelikli olarak bu kullanılır.

  openrouter:
    system_prompt: |
      OpenRouter backend seçildiğinde öncelikli olarak bu kullanılır.
```

Öncelik sırası şöyledir:

```text
Local backend:
generator.local.system_prompt
→ generator.local_system_prompt
→ generator.system_prompt

OpenRouter backend:
generator.openrouter.system_prompt
→ generator.openrouter_system_prompt
→ generator.system_prompt
```

Streamlit arayüzünde **Soru üretici system promptları** bölümü eklendi. Buradan local model ve OpenRouter model için ayrı promptları çalışma sırasında düzenleyebilirsin. Zincirde hangi soru üretici provider seçiliyse, yalnızca ona ait system prompt modele gönderilir.

OpenRouter için eklenen prompt daha katıdır; genel amaçlı API modelinin local fine-tuned model davranışına yaklaşması için format, RAG kullanımı, görsel promptu, tam soru sayısı ve çıktı disiplini daha ayrıntılı anlatılır.

Ayrıca Streamlit'teki `Generator max tokens` üst sınırı 12.000'den 65.535'e çıkarıldı. OpenRouter üretiminde çoklu ve uzun soru çıktıları için `generator.openrouter.max_new_tokens` değeri config içinde ayrı tutulur.

## Soru Metni Düzeltici Halkası

Bu sürümde LLM Judge sonrasında çalışan yeni bir **Soru Metni Düzeltici** halkası eklenmiştir. Bu halka, soru üretici modelin oluşturduğu soruları LLM Judge çıktısını da dikkate alarak son kez inceler ve yalnızca gerekli düzeltmeleri yapar.

Düzeltici özellikle şu hataları hedefler:

- `Doğru Cevap:` alanındaki harfin yanlış yazılması,
- çözüm ile doğru cevap alanının çelişmesi,
- şıklarda birden fazla doğru cevap bulunması,
- soru formatının bozulması,
- şık etiketlerinin iki kere yazılması,
- görsel promptunun çözüm/cevap içermesi,
- soru kökü, şıklar ve çözüm arasında matematiksel tutarsızlık olması.

Config örneği:

```yaml
question_corrector:
  enabled: true
  provider: openrouter
  model: google/gemini-2.5-flash
  temperature: 0.0
  max_tokens: 12000
  gemini:
    api_key_env: GEMINI_API_KEY
    model: gemini-2.5-flash
  openrouter:
    api_key_env: OPENROUTER_API_KEY
    model: google/gemini-2.5-flash
```

Streamlit arayüzünde **5) Soru Metni Düzeltici** bölümünden Gemini API veya OpenRouter API seçilebilir. Düzeltici açıksa HTML soru sayfası, experiment JSON/CSV çıktıları ve görsel üretim halkası düzeltilmiş nihai soru metni üzerinden çalışır. Ham soru üretici çıktısı ayrıca experiment JSON içinde `original_generated_questions` alanında saklanır.

## HTML Soru Sayfası Şık Etiketi Düzeltmesi

HTML soru sayfasında şıklar artık hem tarayıcının `<ol type="A">` etiketiyle hem de kodun manuel `A)` etiketiyle iki defa yazdırılmaz. Model çıktısındaki şıklar parse edilirken seçenek değerinin başındaki tekrar eden `A)`, `A.` veya `A.A)` benzeri etiketler de temizlenir. Böylece soru sayfasında `A.A) 2^5` gibi çift etiketli görüntüler oluşmaz.
