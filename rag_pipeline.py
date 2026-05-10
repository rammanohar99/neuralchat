from sentence_transformers import SentenceTransformer
from transformers import pipeline
import chromadb
import torch

# -------------------------
# 1. Load models
# -------------------------

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

llm = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

# -------------------------
# 2. Create vector DB
# -------------------------

documents = [
    "React is a frontend library used for building UI",
    "FastAPI is a modern backend framework for APIs",
    "MongoDB is a NoSQL database",
    "Node.js is a JavaScript runtime"
]

embeddings = embed_model.encode(documents)

client = chromadb.Client()
collection = client.create_collection(name="rag_docs")

collection.add(
    documents=documents,
    embeddings=embeddings.tolist(),
    ids=["1", "2", "3", "4"]
)

# -------------------------
# 3. Ask question
# -------------------------

query = "Which framework should I use to build backend APIs?"

query_embedding = embed_model.encode([query])

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=2
)

retrieved_docs = results["documents"][0]

# -------------------------
# 4. Build prompt and generate
# -------------------------

context = "\n".join(retrieved_docs)

messages = [
    {"role": "system", "content": "You are a strict assistant. Answer only from the provided context. If the answer is not in the context, say: I don't know."},
    {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"}
]

response = llm(messages, max_new_tokens=200, do_sample=False, return_full_text=False)

print("\n🧠 FINAL ANSWER:\n")
print(response[0]["generated_text"])
