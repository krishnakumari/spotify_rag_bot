import pickle
import warnings
from pathlib import Path
from typing import List, Dict, Any

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_experimental.graph_transformers import LLMGraphTransformer

from backend.config import (
    FAISS_DIR,
    OPENAI_API_KEY,
    get_neo4j_graph,
)

# Suppress non-blocking LangChain sunset warnings in terminal output
warnings.filterwarnings("ignore", category=DeprecationWarning)

CHUNKS_PICKLE_PATH = FAISS_DIR / "bm25_chunks.pkl"

ALLOWED_NODES = [
    "Feature",
    "Technology",
    "Algorithm",
    "Architecture",
    "API",
    "Platform",
    "DataModel",
    "Metric",
]

ALLOWED_RELATIONSHIPS = [
    "USES",
    "POWERS",
    "DEPENDS_ON",
    "INTEGRATES_WITH",
    "OPTIMIZES",
    "PART_OF",
    "PRODUCES",
]


def extract_pdf_documents(pdf_path: Path) -> List[Document]:
    """Extract text page-by-page with PyMuPDF while preserving exact filename and page numbers."""
    documents: List[Document] = []
    doc = pymupdf.open(pdf_path)

    for page_idx in range(len(doc)):
        page_text = doc[page_idx].get_text("text").strip()
        if not page_text:
            continue

        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": pdf_path.name,
                    "page": page_idx + 1,
                },
            )
        )

    doc.close()
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """Split pages into overlapping chunks for FAISS and BM25 indexing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def update_faiss_and_bm25(new_chunks: List[Document]) -> int:
    """Create or append to the local FAISS index and BM25 chunk store."""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY,
    )

    faiss_index_file = FAISS_DIR / "index.faiss"

    if faiss_index_file.exists():
        vector_store = FAISS.load_local(
            str(FAISS_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        vector_store.add_documents(new_chunks)
    else:
        vector_store = FAISS.from_documents(new_chunks, embeddings)

    vector_store.save_local(str(FAISS_DIR))

    existing_chunks: List[Document] = []
    if CHUNKS_PICKLE_PATH.exists():
        with open(CHUNKS_PICKLE_PATH, "rb") as f:
            existing_chunks = pickle.load(f)

    all_chunks = existing_chunks + new_chunks
    with open(CHUNKS_PICKLE_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    return len(all_chunks)


def update_auradb_graph(chunks: List[Document]) -> Dict[str, int]:
    """Extract entities and relationships from chunks and write them to Neo4j AuraDB."""
    graph = get_neo4j_graph()
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=OPENAI_API_KEY,
    )

    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        strict_mode=False,
    )

    graph_documents = transformer.convert_to_graph_documents(chunks)

    graph.add_graph_documents(
        graph_documents,
        baseEntityLabel=True,
        include_source=True,
    )

    total_nodes = sum(len(gd.nodes) for gd in graph_documents)
    total_rels = sum(len(gd.relationships) for gd in graph_documents)

    return {
        "nodes_extracted": total_nodes,
        "relationships_extracted": total_rels,
    }


def ingest_pdf(pdf_path: Path) -> Dict[str, Any]:
    """Full end-to-end ingestion pipeline for a single uploaded Spotify PDF."""
    print(f"[1/3] Extracting text from {pdf_path.name}...")
    raw_docs = extract_pdf_documents(pdf_path)
    if not raw_docs:
        raise ValueError(f"No readable text found in {pdf_path.name}.")

    chunks = split_documents(raw_docs)
    print(f"[2/3] Indexing {len(chunks)} chunks into FAISS and BM25...")
    total_indexed_chunks = update_faiss_and_bm25(chunks)

    print(f"[3/3] Extracting entities & relationships into AuraDB (this may take 15-45s)...")
    graph_stats = update_auradb_graph(chunks)

    return {
        "filename": pdf_path.name,
        "pages_processed": len(raw_docs),
        "chunks_added": len(chunks),
        "total_chunks_in_store": total_indexed_chunks,
        **graph_stats,
    }


if __name__ == "__main__":
    from backend.config import UPLOAD_DIR

    sample_pdfs = list(UPLOAD_DIR.glob("*.pdf"))
    if not sample_pdfs:
        print(f"No PDF found. Place a sample Spotify PDF in: {UPLOAD_DIR}")
    else:
        summary = ingest_pdf(sample_pdfs[0])
        print("Ingestion Summary:", summary)