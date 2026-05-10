# NeuralChat — Self-Hosted AI Conversational Agent

A fully self-hosted RAG (Retrieval-Augmented Generation) conversational agent powered by TinyLlama running locally via Hugging Face Transformers. No third-party AI APIs — everything runs locally.

Built with FastAPI (backend), React + TypeScript (frontend), ChromaDB (vector store), and SentenceTransformers (embeddings).

---

## How It Works

1. Documents are embedded using `all-MiniLM-L6-v2` and stored in ChromaDB.
2. A user question comes in via the TypeScript frontend or REST API.
3. The question is embedded and the most relevant documents are retrieved from ChromaDB.
4. The context + question are passed to Phi-3-mini running locally via Hugging Face Transformers.
5. Phi-3 generates an answer strictly from the retrieved context.

```
User Question (Frontend on :5173)
         │
         ▼
  POST /ask  (FastAPI on :8000)
         │
         ▼
  Embed Question (all-MiniLM-L6-v2)
         │
         ▼
  Query ChromaDB → Top-K Relevant Docs
         │
         ▼
  Build Prompt (Context + Question)
         │
         ▼
  TinyLlama Generates Answer (local)
         │
         ▼
  Return Answer → Frontend
```

---

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| LLM        | TinyLlama-1.1B-Chat (Hugging Face)      |
| Embeddings | all-MiniLM-L6-v2 (SentenceTransformers) |
| Vector DB  | ChromaDB                                |
| Backend    | FastAPI + Uvicorn                       |
| Frontend   | React + TypeScript + Vite               |

---

## Project Structure

```
├── app/
│   ├── main.py          # FastAPI app and /ask endpoint
│   ├── rag_pipeline.py  # Retrieves context and builds prompt
│   ├── embeddings.py    # Loads SentenceTransformer and encodes text
│   ├── vectordb.py      # ChromaDB client, add and query functions
│   └── llm.py           # TinyLlama pipeline for text generation
├── load_data.py         # Script to load sample documents into ChromaDB
├── rag_pipeline.py      # Standalone end-to-end RAG test script
├── embed_test.py        # Test embedding model
├── llm_test.py          # Test TinyLlama generation
├── vectordb_test.py     # Test vector DB storage and retrieval
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Requirements

- Python 3.9+
- Node.js 18+ (for frontend)
- ~4GB RAM minimum
- GPU with CUDA optional (falls back to CPU automatically)

---

## Backend Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

macOS/Linux:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Load sample data into ChromaDB

Run this once before starting the server:

```bash
python load_data.py
```

### 5. Start the backend server

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend runs at `http://localhost:8000`

Swagger UI (interactive docs): `http://localhost:8000/docs`

---

## Frontend Setup

The frontend is a separate React + TypeScript app located in the `RAG-UI` folder.

```bash
cd RAG-UI
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`

Make sure the backend is running on port 8000 before using the frontend.

---

## API Endpoints

### GET /
Returns a welcome message and available endpoints.

### POST /ask
Send a question and get an answer based on stored documents.

Request:
```json
{
  "question": "Which framework should I use to build backend APIs?"
}
```

Response:
```json
{
  "answer": "FastAPI is a modern backend framework for APIs."
}
```

---

## Test Scripts

```bash
# Test embedding model
python embed_test.py

# Test TinyLlama generation
python llm_test.py

# Test vector DB
python vectordb_test.py

# Run full standalone RAG pipeline
python rag_pipeline.py
```

---

## Notes

- TinyLlama and the embedding model are downloaded automatically on first run from Hugging Face (~1.1GB download).
- The model runs on GPU if CUDA is available, otherwise falls back to CPU.
- ChromaDB persists data in the `./chroma_db` directory.
- CORS is open (`*`) for local development — restrict origins before any production deployment.
