from app.embeddings import get_embedding
from app.vectordb import add_documents

documents = [
    "React is a frontend library used for building UI",
    "FastAPI is a modern backend framework for APIs",
    "MongoDB is a NoSQL database",
    "Node.js is a JavaScript runtime"
]

embeddings = get_embedding(documents)

add_documents(documents, embeddings, ["1", "2", "3", "4"])