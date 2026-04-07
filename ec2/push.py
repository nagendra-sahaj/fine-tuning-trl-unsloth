# Run this after merge.py completes successfully.
# Uploads the merged model to HuggingFace Hub.
# Safe to re-run if it fails — HF Hub supports resumable uploads.
#
# Prerequisites:
#   huggingface-cli login   (run once per EC2 session)
#
# Usage: python push.py

from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

# ── Config ────────────────────────────────────────────────────────────────────
MERGED_DIR = "./merged-model"         # output of merge.py
HF_REPO_ID = "nagendra-sahaj/llama-3.2-3b-r1-distill-sft"   # ← update this
PRIVATE    = True                     # set False to make the model public

# ── Verify merged model exists before doing anything ─────────────────────────
required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
for f in required:
    path = os.path.join(MERGED_DIR, f)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {f} in {MERGED_DIR}. "
            "Make sure merge.py completed successfully before running push.py."
        )
print(f"✅ Merged model found at {MERGED_DIR}")

# ── Create repo if it doesn't exist ──────────────────────────────────────────
api = HfApi()
try:
    api.create_repo(
        repo_id=HF_REPO_ID,
        repo_type="model",
        private=PRIVATE,
        exist_ok=True,           # no error if repo already exists
    )
    print(f"Repo ready: https://huggingface.co/{HF_REPO_ID}")
except Exception as e:
    print(f"Repo creation warning (may already exist): {e}")

# ── Upload ────────────────────────────────────────────────────────────────────
# upload_folder handles large files, sharding, and resumable uploads.
# If it fails halfway, re-running will resume from where it stopped.
print("Uploading model files... (this may take 10–20 mins for a 3B fp16 model)")
api.upload_folder(
    folder_path=MERGED_DIR,
    repo_id=HF_REPO_ID,
    repo_type="model",
    commit_message="Add fine-tuned Llama-3.2-3B R1-distill SFT model",
)

print(f"\n✅ Model uploaded successfully!")
print(f"View at: https://huggingface.co/{HF_REPO_ID}")
print("\nNext steps:")
print("  - Go to your repo page and add a model card (README.md)")
print("  - Deploy via HF Inference Endpoints: https://ui.endpoints.huggingface.co")
print("  - Or pull with vllm: python -m vllm.entrypoints.openai.api_server \\")
print(f"        --model {HF_REPO_ID} --dtype bfloat16")
