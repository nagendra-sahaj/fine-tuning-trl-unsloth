# Evaluates base model vs fine-tuned model on the held-out test split.
# Supports two modes:
#   PRE_MERGE=True  — loads base model + LoRA adapter (no merge needed)
#   PRE_MERGE=False — loads fully merged model from MERGED_DIR
#
# Usage: python evaluate.py
#
# pip install transformers datasets torch accelerate peft

import torch
import math
import json
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL_ID  = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_DIR    = "./checkpoints/checkpoint-500"  # for PRE_MERGE mode
MERGED_DIR     = "./merged-model"                # for post-merge mode
TEST_DIR       = "./test-split"
RESULTS_FILE   = "./evaluation_results.json"
MAX_LENGTH     = 2048
MAX_NEW_TOKENS = 512
SAMPLE_COUNT   = 10

# ── Toggle ────────────────────────────────────────────────────────────────────
PRE_MERGE = True   # True = use adapter directly, False = use merged model

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device : {DEVICE}")
print(f"Mode         : {'PRE-MERGE (adapter)' if PRE_MERGE else 'POST-MERGE (merged model)'}")

# ── Load test split ───────────────────────────────────────────────────────────
print("\nLoading test split...")
test_ds = load_from_disk(TEST_DIR)
print(f"Test set size: {len(test_ds)} rows")

# ── Perplexity helper ─────────────────────────────────────────────────────────
def compute_perplexity(model, tokenizer, dataset):
    model.eval()
    total_loss   = 0.0
    total_tokens = 0

    for i in range(len(dataset)):
        enc = tokenizer(
            dataset[i]["text"],
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(DEVICE)

        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])

        n_tokens      = enc["attention_mask"].sum().item()
        total_loss   += out.loss.item() * n_tokens
        total_tokens += n_tokens

        if i % 50 == 0:
            print(f"  {i}/{len(dataset)} rows evaluated...")

    avg_loss   = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return round(avg_loss, 4), round(perplexity, 4)

# ── Generation helper ─────────────────────────────────────────────────────────
def generate_response(model, tokenizer, full_text):
    split_token = "<|start_header_id|>assistant<|end_header_id|>"
    prompt = full_text[:full_text.find(split_token) + len(split_token)] + "\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.3,
            do_sample=True,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        )
    generated     = tokenizer.decode(output[0], skip_special_tokens=True)
    prompt_decoded = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
    return generated[len(prompt_decoded):].strip()

# ── Load model helper ─────────────────────────────────────────────────────────
def load_model(label):
    print(f"\n{'='*60}")
    print(f"Loading: {label}")
    print('='*60)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if label == "finetuned_model":
        if PRE_MERGE:
            # Load adapter on top of base model without merging
            print(f"Attaching LoRA adapter from {ADAPTER_DIR}...")
            model = PeftModel.from_pretrained(base, ADAPTER_DIR)
        else:
            # Load fully merged model
            print(f"Loading merged model from {MERGED_DIR}...")
            del base
            model = AutoModelForCausalLM.from_pretrained(
                MERGED_DIR,
                torch_dtype=torch.float16,
                device_map="auto",
            )
    else:
        model = base

    return model, tokenizer

# ── Evaluate both models ──────────────────────────────────────────────────────
results = {}

for label in ["base_model", "finetuned_model"]:
    model, tokenizer = load_model(label)

    # Perplexity
    print(f"\nComputing perplexity on {len(test_ds)} test rows...")
    avg_loss, perplexity = compute_perplexity(model, tokenizer, test_ds)
    print(f"  avg loss   : {avg_loss}")
    print(f"  perplexity : {perplexity}")

    # Generations
    print(f"\nGenerating {SAMPLE_COUNT} responses...")
    generations = []
    for i in range(min(SAMPLE_COUNT, len(test_ds))):
        response = generate_response(model, tokenizer, test_ds[i]["text"])
        generations.append(response)
        print(f"\n[Sample {i+1}]")
        print(f"Response: {response[:300]}...")

    results[label] = {
        "avg_loss"    : avg_loss,
        "perplexity"  : perplexity,
        "generations" : generations,
    }

    del model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None

# ── Summary table ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("RESULTS SUMMARY")
print('='*60)

base = results["base_model"]
fine = results["finetuned_model"]

print(f"\n{'Metric':<20} {'Base Model':>15} {'Fine-tuned':>15} {'Delta':>10}")
print("-" * 62)
print(f"{'Avg Loss':<20} {base['avg_loss']:>15} {fine['avg_loss']:>15} "
      f"{fine['avg_loss'] - base['avg_loss']:>+10.4f}")
print(f"{'Perplexity':<20} {base['perplexity']:>15} {fine['perplexity']:>15} "
      f"{fine['perplexity'] - base['perplexity']:>+10.4f}")

ppl_improvement = ((base['perplexity'] - fine['perplexity']) / base['perplexity']) * 100
print(f"\nPerplexity improvement : {ppl_improvement:.1f}%")

if ppl_improvement > 0:
    print("✅ Fine-tuned model outperforms base model on test set")
else:
    print("⚠️  Fine-tuned model underperforms — consider more training")

# ── Side by side generations ──────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SIDE BY SIDE GENERATION COMPARISON")
print('='*60)

for i in range(min(SAMPLE_COUNT, len(test_ds))):
    text          = test_ds[i]["text"]
    problem_start = text.find("<|start_header_id|>user<|end_header_id|>") + \
                    len("<|start_header_id|>user<|end_header_id|>")
    problem_end   = text.find("<|eot_id|>")
    problem       = text[problem_start:problem_end].strip()

    print(f"\n[Problem {i+1}]")
    print(f"{problem[:200]}...")
    print(f"\n  BASE      : {base['generations'][i][:300]}...")
    print(f"  FINETUNED : {fine['generations'][i][:300]}...")
    print("-" * 60)

# ── Save results ──────────────────────────────────────────────────────────────
with open(RESULTS_FILE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✅ Full results saved to {RESULTS_FILE}")
print("\nNext steps:")
if PRE_MERGE:
    print("  1. Run merge.py to create the full merged model")
    print("  2. Set PRE_MERGE=False and re-run to evaluate merged model")
    print("  3. Run push.py to upload to HuggingFace Hub")
else:
    print("  1. Run push.py to upload to HuggingFace Hub")
