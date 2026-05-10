from transformers import pipeline
import torch

llm = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

def generate_answer(prompt):
    messages = [
        {"role": "system", "content": "You are a strict assistant. Answer only from the provided context. If the answer is not in the context, say: I don't know."},
        {"role": "user", "content": prompt}
    ]

    response = llm(
        messages,
        max_new_tokens=200,
        do_sample=False,
        return_full_text=False
    )

    answer = response[0]["generated_text"].strip()
    return answer
