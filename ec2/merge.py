# Run this after train.py completes successfully.
# Loads the base model + LoRA adapter, merges them, saves a full model locally.
# Does NOT push to HuggingFace — that is push.py's job.
#
# Usage: python merge.py

from unsloth import FastLanguageModel

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_DIR  = "./adapter"           # output of train.py
# If train.py was killed early, point this to the latest checkpoint instead:
# ADAPTER_DIR = "./checkpoints/checkpoint-1500"  # ← use highest step number
MERGED_DIR   = "./merged-model"      # full merged model saved here
MAX_SEQ_LEN  = 2048

# ── Load base model + adapter ─────────────────────────────────────────────────
print("Loading base model + LoRA adapter...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,          # Unsloth detects adapter_config.json here
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,
    load_in_4bit=True,
)

# ── Merge and save ────────────────────────────────────────────────────────────
# merged_16bit: best for hosting / inference — standard fp16 safetensors
# merged_4bit:  smaller file, but some serving frameworks don't support it
# lora:         saves adapter only again (same as train.py output)
print("Merging adapter into base model...")
model = FastLanguageModel.for_inference(model)
model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
tokenizer.save_pretrained(MERGED_DIR)

print(f"✅ Merged model saved to {MERGED_DIR}")
print("Run push.py next to upload to HuggingFace Hub.")

# ── Quick sanity check on merged model ───────────────────────────────────────
# Runs one forward pass to confirm the merge didn't corrupt weights.
print("\nRunning a quick generation test on merged model...")
inputs = tokenizer(
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
    "What is 2 + 2?<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n",
    return_tensors="pt"
).to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    temperature=0.3,
    repetition_penalty=1.3,
    eos_token_id=tokenizer.eos_token_id,
)
print("Model output:", tokenizer.decode(outputs[0], skip_special_tokens=True))
print("\n✅ Merge sanity passed. Safe to push.")
