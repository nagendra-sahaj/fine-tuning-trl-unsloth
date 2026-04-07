# pip install huggingface_hub
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="nagendra-sahaj/llama-3.2-3b-r1-distill-sft",
    token="your_hf_token"
)

prompt = (
    "<|begin_of_text|>"
    "<|start_header_id|>user<|end_header_id|>\n"
    "Solve: If a train travels 120km in 1.5 hours, what is its speed?\n"
    "<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n"
)

response = client.text_generation(
    prompt,
    max_new_tokens=512,
    temperature=0.3,
    repetition_penalty=1.3,
    stop_sequences=["<|eot_id|>"],
)
print(response)