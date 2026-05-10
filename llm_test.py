from transformers import pipeline
import torch

llm = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

messages = [{"role": "user", "content": "What is React in simple words?"}]

result = llm(messages, max_new_tokens=100, do_sample=False, return_full_text=False)

print(result[0]["generated_text"])
