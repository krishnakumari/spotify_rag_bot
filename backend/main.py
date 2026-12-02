import shutil
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import UPLOAD_DIR, FAISS_DIR, get_neo4j_graph
from backend.ingest import ingest_pdf, CHUNKS_PICKLE_PATH
from backend.retriever import answer_question

app = FastAPI(
    title="Spotify Tech & Feature Hybrid GraphRAG API",
    description="Combines FAISS + BM25 + Cross-Encoder Reranking + Neo4j AuraDB Knowledge Graph.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question about Spotify tech/features")


class AskResponse(BaseModel):
    answer: str
    reranked_chunks: List[Dict[str, Any]]
    graph_triples: List[str]
    guardrails: dict[str, Any] | None = None


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def get_system_stats() -> Dict[str, Any]:
    """Return current counts across uploaded PDFs, local chunk store, and Neo4j AuraDB."""
    pdf_files = [p.name for p in UPLOAD_DIR.glob("*.pdf")]

    total_chunks = 0
    if CHUNKS_PICKLE_PATH.exists():
        import pickle
        with open(CHUNKS_PICKLE_PATH, "rb") as f:
            total_chunks = len(pickle.load(f))

    graph_nodes = 0
    graph_relationships = 0
    try:
        graph = get_neo4j_graph()
        node_res = graph.query("MATCH (n:__Entity__) RETURN count(n) AS count")
        rel_res = graph.query("MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS count")
        graph_nodes = node_res[0]["count"] if node_res else 0
        graph_relationships = rel_res[0]["count"] if rel_res else 0
    except Exception as exc:
        return {
            "uploaded_pdfs": pdf_files,
            "pdf_count": len(pdf_files),
            "total_chunks": total_chunks,
            "faiss_ready": (FAISS_DIR / "index.faiss").exists(),
            "auradb_nodes": graph_nodes,
            "auradb_relationships": graph_relationships,
            "auradb_error": str(exc),
        }

    return {
        "uploaded_pdfs": pdf_files,
        "pdf_count": len(pdf_files),
        "total_chunks": total_chunks,
        "faiss_ready": (FAISS_DIR / "index.faiss").exists(),
        "auradb_nodes": graph_nodes,
        "auradb_relationships": graph_relationships,
    }


@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Upload one or more Spotify PDFs and ingest into FAISS, BM25, and AuraDB."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: List[Dict[str, Any]] = []

    for upload in files:
        if not upload.filename or not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file '{upload.filename}'. Only PDF files are supported.",
            )

        safe_filename = Path(upload.filename).name
        destination = UPLOAD_DIR / safe_filename

        with open(destination, "wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)

        try:
            summary = ingest_pdf(destination)
            results.append(summary)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to ingest '{safe_filename}': {str(exc)}",
            )

    return {
        "message": f"Successfully processed {len(results)} PDF(s).",
        "files": results,
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """Answer a question using FAISS + BM25 + Cross-Encoder Rerank + Neo4j AuraDB."""
    try:
        result = answer_question(payload.question.strip())
        return AskResponse(
            answer=result["answer"],
            reranked_chunks=result["reranked_chunks"],
            graph_triples=result["graph_triples"],
            guardrails=result.get("guardrails"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(exc)}")