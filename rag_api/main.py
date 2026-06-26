"""
main.py

FastAPI wrapper around the RAG pipeline you built in document.ipynb.

Endpoints:
    GET  /health            -> liveness check
    GET  /stats              -> how many docs are in the vector store
    POST /ingest              -> load + chunk + embed + store files from data/
    POST /ingest/upload      -> upload a file directly, then ingest it
    POST /query                -> retrieve relevant chunks for a question
    POST /ask                  -> retrieve chunks AND generate an answer with Gemini
    POST /reset                -> wipe the collection and start fresh

Run with:
    uvicorn main:app --reload --port 8000
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from google import genai
from pydantic import BaseModel

from embedding_manager import EmbeddingManager
from vector_store import VectorStore
from rag_retriever import RAGRetriever
from document_processor import load_all_documents, split_documents

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DATA_DIR = "../rag/data"
VECTOR_STORE_DIR = "../rag/data/vector_store"
COLLECTION_NAME = "pdf_documents"

state = {
    "embedding_manager": None,
    "vector_store": None,
    "retriever": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up RAG API...")
    state["embedding_manager"] = EmbeddingManager()
    state["vector_store"] = VectorStore(
        collection_name=COLLECTION_NAME, persist_directory=VECTOR_STORE_DIR
    )
    state["retriever"] = RAGRetriever(state["vector_store"], state["embedding_manager"])
    yield
    print("Shutting down RAG API...")


app = FastAPI(
    title="RAG API",
    description="API wrapper for the document retrieval pipeline",
    version="1.0.0",
    lifespan=lifespan,
)


class IngestRequest(BaseModel):
    directory: Optional[str] = DATA_DIR
    chunk_size: int = 1000
    chunk_overlap: int = 200


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    total_in_collection: int


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    score_threshold: float = 2.0


class RetrievedChunk(BaseModel):
    id: str
    content: str
    metadata: dict
    similarity_score: float
    distance: float
    rank: int


class QueryResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]
    count: int


class AskRequest(BaseModel):
    query: str
    top_k: int = 5
    score_threshold: float = 2.0


class AskResponse(BaseModel):
    answer: str
    sources: List[RetrievedChunk]


class StatsResponse(BaseModel):
    collection_name: str
    total_documents: int


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse)
def stats():
    vs = state["vector_store"]
    return StatsResponse(
        collection_name=vs.collection_name,
        total_documents=vs.collection.count(),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    """
    Load every PDF/DOCX/TXT file in `directory`, chunk it, embed it,
    and add it to the vector store.
    """
    directory = Path(req.directory)
    if not directory.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {directory}")

    documents = load_all_documents(str(directory))
    if not documents:
        return IngestResponse(documents_loaded=0, chunks_created=0,
                               total_in_collection=state["vector_store"].collection.count())

    chunks = split_documents(
        documents, chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap
    )

    texts = [c.page_content for c in chunks]
    embeddings = state["embedding_manager"].generate_embeddings(texts)
    state["vector_store"].add_documents(chunks, embeddings)

    return IngestResponse(
        documents_loaded=len(documents),
        chunks_created=len(chunks),
        total_in_collection=state["vector_store"].collection.count(),
    )


@app.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(
    file: UploadFile = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    """
    Upload a single PDF / DOCX / TXT file, save it into data/text_files,
    then run it through the same load -> split -> embed -> store pipeline.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx", ".txt"):
        raise HTTPException(
            status_code=400, detail="Only .pdf, .docx, and .txt files are supported"
        )

    upload_dir = Path(DATA_DIR) / "text_files"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename

    with open(dest, "wb") as f:
        f.write(await file.read())

    documents = load_all_documents(str(upload_dir))
    documents = [d for d in documents if d.metadata.get("source_file") == file.filename]

    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = [c.page_content for c in chunks]
    embeddings = state["embedding_manager"].generate_embeddings(texts)
    state["vector_store"].add_documents(chunks, embeddings)

    return IngestResponse(
        documents_loaded=len(documents),
        chunks_created=len(chunks),
        total_in_collection=state["vector_store"].collection.count(),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Retrieve the most relevant chunks for a natural-language query."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    results = state["retriever"].retrieve(
        query=req.query, top_k=req.top_k, score_threshold=req.score_threshold
    )
    return QueryResponse(query=req.query, results=results, count=len(results))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Retrieve relevant chunks, then ask Gemini to answer using only that context."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    try:
        results = state["retriever"].retrieve(
            query=req.query, top_k=req.top_k, score_threshold=req.score_threshold
        )

        if not results:
            return AskResponse(
                answer="I couldn't find anything relevant to answer that.", sources=[]
            )

        context = "\n\n".join(r["content"] for r in results)

        prompt = f"""Answer the question using only the context below.
If the context doesn't contain the answer, say you don't know.

Context:
{context}

Question: {req.query}

Answer in clear, well-organized sentences."""

        completion = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        answer = completion.text

        return AskResponse(answer=answer, sources=results)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")

@app.post("/reset")
def reset():
    """Wipe the existing collection and start fresh."""
    state["vector_store"].reset()
    return {"status": "reset", "total_documents": state["vector_store"].collection.count()}