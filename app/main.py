from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel

from app.rag_pipeline import run_rag
from app.llm import generate_answer

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "RAG Conversational Agent API", "docs": "/docs", "ask_endpoint": "/ask"}

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_question(request: QueryRequest):

    prompt = run_rag(request.question)

    answer = generate_answer(prompt)

    return {"answer": answer}