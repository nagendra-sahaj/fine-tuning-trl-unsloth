# Compares base Llama-3.2-3B-Instruct vs your fine-tuned model
# on the same prompts side by side.
#
# Usage: uv run compare_models.py
# pip install transformers torch accelerate

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL_PATH      = "meta-llama/Llama-3.2-3B-Instruct"   # downloads from HF (~6GB)
FINETUNED_MODEL_PATH = "/Users/nagendra/projects/prototypes/fine-tuning-trl/ec2-backup/merged-model"  # local copy
HF_TOKEN             = "your_hf_token"   # needed for base model (gated)

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {DEVICE}")

# ── Test prompts ──────────────────────────────────────────────────────────────
PROMPTS = [
    "Solve for x: 3x + 7 = 22",
    "A train travels 120km in 1.5 hours. What is its speed in km/h?",
    "If f(x) = x^2 - 4x + 3, find the roots of f(x) = 0.",
    "A rectangle has perimeter 36cm and length 10cm. Find its area.",
]

# ── Format prompt in Llama chat template ─────────────────────────────────────
def format_prompt(problem):
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{problem}\n"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )

# ── Generate response ─────────────────────────────────────────────────────────
def generate(model, tokenizer, prompt, max_new_tokens=512):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        )
    full   = tokenizer.decode(output[0], skip_special_tokens=True)
    prompt_decoded = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
    return full[len(prompt_decoded):].strip()

# ── Load model helper ─────────────────────────────────────────────────────────
def load_model(path, token=None):
    print(f"\nLoading: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        token=token,
        torch_dtype=torch.float16,
        device_map={"": DEVICE},
    )
    model.eval()
    return model, tokenizer

# ── Run comparison ────────────────────────────────────────────────────────────
results = {}

for label, path, token in [
    ("BASE MODEL",       BASE_MODEL_PATH,      HF_TOKEN),
    ("FINE-TUNED MODEL", FINETUNED_MODEL_PATH, None),
]:
    model, tokenizer = load_model(path, token)
    responses = []

    for prompt in PROMPTS:
        response = generate(model, tokenizer, format_prompt(prompt))
        responses.append(response)

    results[label] = responses

    # Free memory before loading next model
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()

# ── Print side by side ────────────────────────────────────────────────────────
print("\n" + "="*70)
print("COMPARISON RESULTS")
print("="*70)

for i, prompt in enumerate(PROMPTS):
    print(f"\n{'─'*70}")
    print(f"[Problem {i+1}] {prompt}")
    print(f"{'─'*70}")
    for label in ["BASE MODEL", "FINE-TUNED MODEL"]:
        print(f"\n▶ {label}:")
        print(results[label][i])

print("\n" + "="*70)
print("Done! Compare the reasoning depth between base and fine-tuned above.")
