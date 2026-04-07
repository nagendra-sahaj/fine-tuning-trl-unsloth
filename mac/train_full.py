# pip install trl transformers datasets peft accelerate
#
# No unsloth on Mac — uses standard PEFT + SFTTrainer with MPS backend.
# Purpose: verify the full training pipeline (data split, formatting,
# LoRA, val eval, early stopping) works before spinning up EC2.

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# ── Device ────────────────────────────────────────────────────────────────────
assert torch.backends.mps.is_available(), "MPS not available — check PyTorch version"
device = torch.device("mps")
print(f"Using device: {device}")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "meta-llama/Llama-3.2-3B-Instruct"
DATASET_NAME = "ServiceNow-AI/R1-Distill-SFT"
DATASET_CFG  = "v0"
OUTPUT_DIR   = "./mac-sanity-output"
MAX_SEQ_LEN  = 512          # shorter on Mac to keep memory low
FORMAT_MODE  = "augmented"
SANITY_ROWS  = 200          # small enough to run in a few minutes

# ── Split sizes (out of SANITY_ROWS) ─────────────────────────────────────────
TRAIN_SIZE   = 160
VAL_SIZE     = 20
# test = remaining 20 rows

# ── Early stopping ────────────────────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 3
EVAL_STEPS = 10             # eval frequently on small sanity dataset

# ── Load Model & Tokenizer ────────────────────────────────────────────────────
# No BitsAndBytesConfig on MPS — load in float16 directly
print(f"Loading {BASE_MODEL}...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,             # ✅ fixed: torch_dtype deprecated
    device_map={"": device},
    trust_remote_code=True,
)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── Dataset ───────────────────────────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_NAME, DATASET_CFG, split="train")

original_len = len(dataset)
dataset = dataset.filter(
    lambda x: len(x["reannotated_assistant_content"].split()) < 1500
)
print(f"Dataset size: {original_len} → {len(dataset)} rows after length filter "
      f"({original_len - len(dataset)} removed)")

# Take only SANITY_ROWS for local testing
dataset = dataset.select(range(SANITY_ROWS))
print(f"Using {SANITY_ROWS} rows for Mac sanity check")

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
train_ds = dataset.select(range(TRAIN_SIZE))
val_ds   = dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE))
test_ds  = dataset.select(range(TRAIN_SIZE + VAL_SIZE, SANITY_ROWS))

print(f"Split → train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)}")

# Save test split — mirrors EC2 behaviour
test_ds.save_to_disk("./mac-test-split")
print("Test split saved to ./mac-test-split")

# ── LoRA Config ───────────────────────────────────────────────────────────────
# Smaller rank on Mac to reduce memory usage
lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

# ── Training Config ───────────────────────────────────────────────────────────
sft_cfg = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=1,   # keep at 1 on Mac
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=True,                       # fp16 on Mac MPS (not bf16)
    bf16=False,
    logging_steps=5,
    max_length=MAX_SEQ_LEN,          # ✅ max_length not max_seq_length
    dataset_text_field="text",
    completion_only_loss=True,
    packing=False,                   # keep off on Mac for stability
    report_to="none",

    # ── Checkpointing ────────────────────────────────────────────────────────
    save_strategy="steps",
    save_steps=10,
    save_total_limit=3,

    # ── Validation + early stopping ──────────────────────────────────────────
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    per_device_eval_batch_size=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

# ── Trainer ───────────────────────────────────────────────────────────────────
# Note: no tokenizer param — SFTTrainer reads it from the model ✅
trainer = SFTTrainer(
    model=model,
    args=sft_cfg,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    peft_config=lora_cfg,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE
        )
    ],
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("Starting Mac sanity training...")
trainer.train()

# ── Save adapter ──────────────────────────────────────────────────────────────
# load_best_model_at_end=True means this saves the best checkpoint,
# not necessarily the last step.
trainer.model.save_pretrained("./mac-adapter")  # ✅ trainer.model not model
tokenizer.save_pretrained("./mac-adapter")
print("✅ Best adapter saved to ./mac-adapter")

# ── Quick validation loss summary ─────────────────────────────────────────────
print("\nTraining log summary:")
for entry in trainer.state.log_history:
    if "eval_loss" in entry:
        print(f"  step {entry['step']:>4} | eval_loss: {entry['eval_loss']:.4f}")

print("\n✅ Mac sanity complete!")
print("If train/val loss decreased and early stopping logic fired correctly,")
print("the EC2 script is ready to run. Flip SANITY=False in train.py.")
