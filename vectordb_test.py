from sentence_transformers import SentenceTransformer
import chromadb

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Sample documents
documents = [
    "React is a frontend library",
    "FastAPI is used for building APIs",
    "MongoDB is a NoSQL database",
    "Node.js is a runtime for JavaScript"
]

# 3. Convert to embeddings
embeddings = model.encode(documents)

# 4. Create vector DB
client = chromadb.Client()
collection = client.create_collection(name="demo_docs")

# 5. Store in vector DB
collection.add(
    documents=documents,
    embeddings=embeddings.tolist(),
    ids=["1", "2", "3", "4"]
)

# 6. Ask a question
query = "Which tool is used to build backend APIs?"

query_embedding = model.encode([query])

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=2
)

print(results["documents"])