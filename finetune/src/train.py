import os
import gc
import torch

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ============================================================
# ORTAM AYARLARI
# ============================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================================================
# DOSYA YOLLARI
# ============================================================

MODEL_DIR = r"D:\models\models\gemma-3-12b-it"

OUTPUT_DIR = r"C:\Users\Truva\Desktop\finalProject\Fine-tune\results\gemma-3-12b-it-lora"

TRAIN_FILE = r"C:\Users\Truva\Desktop\finalProject\Fine-tune\data\train.jsonl"
VAL_FILE = r"C:\Users\Truva\Desktop\finalProject\Fine-tune\data\val.jsonl"


# ============================================================
# EĞİTİM AYARLARI
# ============================================================

MAX_SEQ_LENGTH = 1024

NUM_EPOCHS = 2
LEARNING_RATE = 2e-4

TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def check_system():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA görünmüyor. NVIDIA GPU aktif değil.")

    print("=" * 80)
    print("Sistem kontrolü")
    print("=" * 80)
    print("Torch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
    print("=" * 80)


def check_files():
    required = [
        os.path.join(MODEL_DIR, "config.json"),
        TRAIN_FILE,
        VAL_FILE,
    ]

    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Bulunamadı: {path}")


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    print("Tokenizer yüklendi.")
    print("pad_token_id:", tokenizer.pad_token_id)
    print("eos_token_id:", tokenizer.eos_token_id)
    print("bos_token_id:", tokenizer.bos_token_id)

    return tokenizer


def build_text_dataset(tokenizer):
    raw_dataset = load_dataset(
        "json",
        data_files={
            "train": TRAIN_FILE,
            "validation": VAL_FILE,
        },
    )

    def format_messages(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    text_dataset = raw_dataset.map(
        format_messages,
        remove_columns=raw_dataset["train"].column_names,
        desc="Chat template uygulanıyor",
    )

    print("Train örnek sayısı:", len(text_dataset["train"]))
    print("Validation örnek sayısı:", len(text_dataset["validation"]))
    print("İlk örnek:")
    print(text_dataset["train"][0]["text"][:800])

    return text_dataset


def tokenize_dataset(text_dataset, tokenizer):
    def tokenize_function(example):
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,

            # KRİTİK:
            # Gemma 3 mask hatasının ana sebeplerinden biri token_type_ids.
            # Bunu kesinlikle üretmiyoruz.
            return_token_type_ids=False,
        )

        # Güvenlik: yine de geldiyse siliyoruz.
        tokenized.pop("token_type_ids", None)

        return tokenized

    tokenized_dataset = text_dataset.map(
        tokenize_function,
        batched=False,
        remove_columns=["text"],
        desc="Tokenize ediliyor",
    )

    # Güvenlik: dataset column olarak token_type_ids tutuyorsa kaldır.
    for split in ["train", "validation"]:
        if "token_type_ids" in tokenized_dataset[split].column_names:
            tokenized_dataset[split] = tokenized_dataset[split].remove_columns(["token_type_ids"])

    print("Tokenized columns:", tokenized_dataset["train"].column_names)

    return tokenized_dataset


def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("Model yükleniyor...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,

        # Gemma 3 + SDPA mask hatalarını önlemek için eager.
        attn_implementation="eager",
    )

    model.config.use_cache = False

    if getattr(model.config, "pad_token_id", None) is None:
        setattr(model.config, "pad_token_id", 0)

    if getattr(model.config, "eos_token_id", None) is None:
        setattr(model.config, "eos_token_id", 1)

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.pad_token_id = getattr(model.config, "pad_token_id", 0)
        model.generation_config.eos_token_id = getattr(model.config, "eos_token_id", 1)

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    print("Model yüklendi.")

    return model


def apply_lora(model):
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 80)
    print("Gemma 3 12B Stable QLoRA Fine-tune")
    print("=" * 80)
    print("MODEL_DIR:", MODEL_DIR)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("TRAIN_FILE:", TRAIN_FILE)
    print("VAL_FILE:", VAL_FILE)
    print("MAX_SEQ_LENGTH:", MAX_SEQ_LENGTH)
    print("=" * 80)

    check_system()
    check_files()
    clear_memory()

    tokenizer = load_tokenizer()

    text_dataset = build_text_dataset(tokenizer)
    tokenized_dataset = tokenize_dataset(text_dataset, tokenizer)

    model = load_model()
    model = apply_lora(model)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

        num_train_epochs=NUM_EPOCHS,

        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,

        learning_rate=LEARNING_RATE,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        logging_steps=5,

        eval_strategy="steps",
        eval_steps=50,

        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,

        bf16=True,
        fp16=False,

        optim="paged_adamw_8bit",

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        report_to="tensorboard",

        remove_unused_columns=True,

        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
    )

    print("=" * 80)
    print("Eğitim başlıyor...")
    print("=" * 80)

    trainer.train()

    print("=" * 80)
    print("Adapter kaydediliyor...")
    print("=" * 80)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("=" * 80)
    print("Eğitim tamamlandı.")
    print("LoRA adapter klasörü:")
    print(OUTPUT_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()