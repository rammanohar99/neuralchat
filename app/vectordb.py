import chromadb

client = chromadb.Client(
    chromadb.config.Settings(
        persist_directory="./chroma_db"
    )
)

collection = client.create_collection(name="rag_docs")

def add_documents(documents, embeddings, ids):
    collection.add(
        documents=documents,
        embeddings=embeddings.tolist(),
        ids=ids
    )

def query_vector_db(query_embedding, n_results=2):
    return collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=n_results
    )