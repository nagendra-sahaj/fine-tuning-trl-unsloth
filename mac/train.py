# pip install trl transformers datasets peft accelerate

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# ── Device ────────────────────────────────────────────────────────────────────
assert torch.backends.mps.is_available(), "MPS not available. Check PyTorch version."
device = torch.device("mps")
print(f"Using device: {device}")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "meta-llama/Llama-3.2-3B-Instruct"
DATASET_NAME = "ServiceNow-AI/R1-Distill-SFT"
DATASET_CFG  = "v0"
OUTPUT_DIR   = "./r1-distill-llama3.2-mac-sanity"
MAX_SEQ_LEN  = 1024
SANITY_ROWS  = 200

# ── Formatting approaches ─────────────────────────────────────────────────────
# Toggle this to switch between the two strategies:
#
#   "r1_only"   — problem → reannotated_assistant_content (pure CoT distillation)
#   "augmented" — problem + ground truth solution → reannotated_assistant_content
#                 (model sees the correct answer and learns reasoning toward it)
#
FORMAT_MODE = "augmented"  # or "r1_only"

def format_example(example):
    prob  = example["problem"]
    sol   = example["solution"]                       # ground truth (short answer)
    r1    = example["reannotated_assistant_content"]  # R1 CoT + answer

    if FORMAT_MODE == "r1_only":
        # Standard CoT distillation — no solution column used
        user_msg = prob

    elif FORMAT_MODE == "augmented":
        # Ground truth answer is given in the user turn as a hint/anchor.
        # The model learns to produce reasoning that arrives at this answer.
        user_msg = (
            f"{prob}\n\n"
            f"[Ground truth answer for verification: {sol}]"
        )

    return {
        "text": (
            f"<|begin_of_text|>"
            f"<|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n{r1}<|eot_id|>"
        )
    }

# ── Load Model & Tokenizer ────────────────────────────────────────────────────
# Note: Llama models are gated on HuggingFace — make sure you have accepted the
# license at https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
# and run: huggingface-cli login
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map={"": device},
    trust_remote_code=True,
)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset = load_dataset(DATASET_NAME, DATASET_CFG, split="train")
dataset = dataset.select(range(SANITY_ROWS))
dataset = dataset.map(format_example, remove_columns=dataset.column_names)

# ── LoRA Config ───────────────────────────────────────────────────────────────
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
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=True,
    bf16=False,
    logging_steps=10,
    save_strategy="no",
    max_length=MAX_SEQ_LEN,
    dataset_text_field="text",
    packing=False,
    report_to="none",
)

# ── Trainer ───────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    # tokenizer=tokenizer,
    args=sft_cfg,
    train_dataset=dataset,
    peft_config=lora_cfg,
)

# ── Train ─────────────────────────────────────────────────────────────────────
print(f"Format mode : {FORMAT_MODE}")
print(f"Sanity check: {SANITY_ROWS} rows | {BASE_MODEL}")
trainer.train()
print("✅ Sanity check complete! Pipeline works. Ready to scale on EC2.")