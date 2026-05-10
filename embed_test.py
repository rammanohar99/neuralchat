from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "React is a frontend library",
    "FastAPI is a backend framework",
    "MongoDB is a database"
]

embeddings = model.encode(sentences)

print(embeddings.shape)
print(embeddings[0][:5])