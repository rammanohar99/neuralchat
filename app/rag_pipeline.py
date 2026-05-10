from app.embeddings import get_embedding
from app.vectordb import query_vector_db

def run_rag(query):

    query_embedding = get_embedding([query])

    results = query_vector_db(query_embedding)

    retrieved_docs = results["documents"][0]

    context = "\n".join(retrieved_docs)

    prompt = f"""Context:
{context}

Question:
{query}"""

    return prompt