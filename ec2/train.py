# ── Install ───────────────────────────────────────────────────────────────────
# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# pip install trl transformers datasets peft accelerate bitsandbytes

import unsloth  # must be first import before trl/transformers/peft
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel
from transformers import GenerationConfig, EarlyStoppingCallback

# ── Toggle before each run ────────────────────────────────────────────────────
SANITY = True   # True = 200 rows → flip to False for full run
RESUME = False  # True = resume from latest checkpoint in ./checkpoints

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "meta-llama/Llama-3.2-3B-Instruct"
DATASET_NAME = "ServiceNow-AI/R1-Distill-SFT"
DATASET_CFG  = "v0"
ADAPTER_DIR  = "./adapter"
MAX_SEQ_LEN  = 2048
FORMAT_MODE  = "augmented"
SANITY_ROWS  = 200
NUM_EPOCHS   = 1 if SANITY else 2

# ── Data split ratios ─────────────────────────────────────────────────────────
TRAIN_RATIO = 0.90
VAL_RATIO   = 0.05
TEST_RATIO  = 0.05   # saved to disk, used in evaluate.py after training

# ── Early stopping ────────────────────────────────────────────────────────────
# Stop training if val loss doesn't improve for this many evals in a row.
# Each eval happens every EVAL_STEPS steps.
EARLY_STOPPING_PATIENCE = 3
EVAL_STEPS = 250   # evaluate val set every 250 steps (same as checkpoint interval)

# ── Load Model ────────────────────────────────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.generation_config = GenerationConfig(
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    repetition_penalty=1.1,
)

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset = load_dataset(DATASET_NAME, DATASET_CFG, split="train")
original_len = len(dataset)
dataset = dataset.filter(
    lambda x: len(x["reannotated_assistant_content"].split()) < 1500
)
print(f"Dataset size: {original_len} → {len(dataset)} rows after length filter "
      f"({original_len - len(dataset)} removed)")

def format_example(example):
    prob = example["problem"]
    sol  = example["solution"]
    r1   = example["reannotated_assistant_content"]
    user_msg = (
        f"{prob}\n\n[Ground truth answer for verification: {sol}]"
        if FORMAT_MODE == "augmented" else prob
    )
    return {
        "text": (
            f"<|begin_of_text|>"
            f"<|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n{r1}<|eot_id|>"
        )
    }

dataset = dataset.map(format_example, remove_columns=dataset.column_names)

# ── Train / Val / Test split ──────────────────────────────────────────────────
if SANITY:
    # In sanity mode: small fixed splits just to verify the eval pipeline works
    dataset    = dataset.select(range(SANITY_ROWS))
    train_size = 160
    val_size   = 20
    # test = remaining 20 rows
    train_ds   = dataset.select(range(train_size))
    val_ds     = dataset.select(range(train_size, train_size + val_size))
    test_ds    = dataset.select(range(train_size + val_size, SANITY_ROWS))
    print(f"⚠️  SANITY mode | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
else:
    n          = len(dataset)
    train_end  = int(n * TRAIN_RATIO)
    val_end    = int(n * (TRAIN_RATIO + VAL_RATIO))
    train_ds   = dataset.select(range(train_end))
    val_ds     = dataset.select(range(train_end, val_end))
    test_ds    = dataset.select(range(val_end, n))
    print(f"🚀 FULL training | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

# Save test split to disk now — independent of training outcome.
# evaluate.py will load this after training completes.
test_ds.save_to_disk("./test-split")
print("✅ Test split saved to ./test-split")

# ── Training Config ───────────────────────────────────────────────────────────
sft_cfg = SFTConfig(
    output_dir="./checkpoints",
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    bf16=True,
    logging_steps=10 if SANITY else 50,
    max_length=MAX_SEQ_LEN,
    dataset_text_field="text",
    completion_only_loss=True,
    packing=True,
    report_to="none",
    optim="adamw_8bit",

    # ── Checkpointing ────────────────────────────────────────────────────────
    save_strategy="steps",
    save_steps=250,
    save_total_limit=5,

    # ── Validation + early stopping ──────────────────────────────────────────
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,           # evaluate val set every 250 steps
    per_device_eval_batch_size=4,
    load_best_model_at_end=True,     # restores best checkpoint when training ends
    metric_for_best_model="eval_loss",
    greater_is_better=False,         # lower eval_loss = better
)

# ── Fix EOS token — patch before SFTTrainer init ─────────────────────────────
# Unsloth's legacy tokenizer sets <EOS_TOKEN> which doesn't exist in Llama's
# vocabulary. Directly patch the underlying fast tokenizer special tokens map.
eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
tokenizer.eos_token = "<|eot_id|>"
tokenizer.eos_token_id = eot_id
model.config.eos_token_id = eot_id
# Force the underlying tokenizer backend to reflect the correct EOS
tokenizer._tokenizer.no_truncation()
import json
str_vocab = tokenizer._tokenizer.to_str()
str_vocab = str_vocab.replace('"eos_token": "<EOS_TOKEN>"', f'"eos_token": "<|eot_id|>"')
from tokenizers import Tokenizer as HFTokenizer
tokenizer._tokenizer = HFTokenizer.from_str(str_vocab)

# ── Trainer ───────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    args=sft_cfg,
    train_dataset=train_ds,
    eval_dataset=val_ds,             # val set evaluated during training
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE
            # stops if val loss doesn't improve for 3 consecutive evals
        )
    ],
)

# ── Train ─────────────────────────────────────────────────────────────────────
trainer.train(resume_from_checkpoint=RESUME)

# ── Save best adapter ─────────────────────────────────────────────────────────
# load_best_model_at_end=True means the model in memory is already
# the best checkpoint — not necessarily the last one.
trainer.model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"✅ Best adapter saved to {ADAPTER_DIR}")

if SANITY:
    print("Sanity check passed! Set SANITY=False and re-run for full training.")
else:
    print("Training complete. Run merge.py next.")
