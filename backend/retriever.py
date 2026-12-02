import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pickle
from typing import List, Dict, Any
from backend.guardrails import run_input_guardrail, run_output_guardrail
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder
from pydantic import BaseModel, Field

from backend.config import (
    FAISS_DIR,
    OPENAI_API_KEY,
    get_neo4j_graph,
)

CHUNKS_PICKLE_PATH = FAISS_DIR / "bm25_chunks.pkl"

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


class QueryEntities(BaseModel):
    entities: List[str] = Field(
        default_factory=list,
        description="Key Spotify features, technologies, pages, components, algorithms, APIs, or architectural terms in the question.",
    )


def _get_source_and_page(metadata: Dict[str, Any]) -> tuple[str, Any]:
    """Safely resolve source filename and page number even if metadata keys are None or differently named."""
    source = (
        metadata.get("source")
        or metadata.get("source_file")
        or metadata.get("file_name")
        or "spotify_web_app_architecture.pdf"
    )
    page = (
        metadata.get("page")
        if metadata.get("page") is not None
        else metadata.get("page_number", "N/A")
    )
    return str(source), page


def retrieve_vector_and_bm25(query: str, k: int = 12) -> List[Document]:
    """Retrieve broad candidate chunks from both FAISS and BM25, then deduplicate."""
    faiss_index_file = FAISS_DIR / "index.faiss"
    if not faiss_index_file.exists() or not CHUNKS_PICKLE_PATH.exists():
        raise FileNotFoundError("Vector/BM25 indexes not found. Please upload and ingest a PDF first.")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY,
    )
    vector_store = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    faiss_docs = vector_store.similarity_search(query, k=k)

    with open(CHUNKS_PICKLE_PATH, "rb") as f:
        all_chunks: List[Document] = pickle.load(f)

    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = k
    bm25_docs = bm25_retriever.invoke(query)

    seen = set()
    merged_docs: List[Document] = []
    for doc in faiss_docs + bm25_docs:
        src, pg = _get_source_and_page(doc.metadata)
        key = (src, pg, doc.page_content[:120])
        if key not in seen:
            seen.add(key)
            merged_docs.append(doc)

    return merged_docs


def rerank_documents(
    query: str,
    docs: List[Document],
    top_n: int = 5,
    min_score: float = -2.0,
) -> List[Dict[str, Any]]:
    """Score merged FAISS + BM25 documents with a Cross-Encoder and return top_n high-precision results."""
    if not docs:
        return []

    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs = sorted(
        zip(docs, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    top_results: List[Dict[str, Any]] = []
    for doc, score in scored_docs[:top_n]:
        numeric_score = round(float(score), 4)
        if numeric_score < min_score:
            continue
        src, pg = _get_source_and_page(doc.metadata)
        top_results.append(
            {
                "content": doc.page_content,
                "source": src,
                "page": pg,
                "rerank_score": numeric_score,
            }
        )

    return top_results


def rerank_triples(
    query: str,
    triples: List[str],
    top_n: int = 8,
    min_score: float = -2.0,
) -> List[str]:
    """Rerank Neo4j graph triples with the Cross-Encoder so irrelevant 2-hop edges are filtered out."""
    if not triples:
        return []

    pairs = [
        [query, t.replace("(", "").replace(")", "").replace("-[", " ").replace("]->", " ")]
        for t in triples
    ]
    scores = reranker.predict(pairs)

    scored_triples = sorted(
        zip(triples, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        triple
        for triple, score in scored_triples[:top_n]
        if float(score) >= min_score
    ]


def retrieve_auradb_context(query: str, limit: int = 30) -> Dict[str, List[str]]:
    """Extract entities from the query, traverse 1-to-2 hop relationships, rerank triples, and fetch linked source chunks."""
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=OPENAI_API_KEY,
    )
    extractor = llm.with_structured_output(QueryEntities)
    extracted = extractor.invoke(
        "Extract all technical concepts, features, architectures, frontend/backend terms, or keywords from this question:\n"
        + query
    )

    keywords = [kw.strip().lower() for kw in extracted.entities if kw.strip()]
    if not keywords:
        keywords = [w.strip("?.,!").lower() for w in query.split() if len(w) > 3]

    graph = get_neo4j_graph()

    # 1. Traverse 1-to-2 hop entity relationships
    rel_cypher = """
    MATCH (n:__Entity__)-[r1]-(m:__Entity__)
    WHERE ANY(kw IN $keywords WHERE toLower(n.id) CONTAINS kw OR toLower(m.id) CONTAINS kw)
    OPTIONAL MATCH (m)-[r2]-(k:__Entity__)
    WHERE k <> n
    RETURN DISTINCT
        n.id AS n1,
        type(r1) AS rel1,
        m.id AS n2,
        type(r2) AS rel2,
        k.id AS n3
    LIMIT $limit
    """
    records = graph.query(rel_cypher, params={"keywords": keywords, "limit": limit})

    raw_triples: List[str] = []
    seen_triples = set()
    for rec in records:
        if rec.get("n1") and rec.get("n2"):
            t1 = "({}) -[{}]-> ({})".format(rec["n1"], rec["rel1"], rec["n2"])
            if t1 not in seen_triples:
                seen_triples.add(t1)
                raw_triples.append(t1)
        if rec.get("n2") and rec.get("n3") and rec.get("rel2"):
            t2 = "({}) -[{}]-> ({})".format(rec["n2"], rec["rel2"], rec["n3"])
            if t2 not in seen_triples:
                seen_triples.add(t2)
                raw_triples.append(t2)

    filtered_triples = rerank_triples(query, raw_triples, top_n=8, min_score=-5.0)

    # 2. Fetch source Document chunks linked to matched graph entities
    doc_cypher = """
    MATCH (d:Document)-[:MENTIONS]->(n:__Entity__)
    WHERE ANY(kw IN $keywords WHERE toLower(n.id) CONTAINS kw)
    RETURN DISTINCT d.text AS text, d.source AS source, d.page AS page
    LIMIT 3
    """
    doc_records = graph.query(doc_cypher, params={"keywords": keywords})
    graph_docs = []
    for r in doc_records:
        if r.get("text"):
            src = r.get("source") or "spotify_web_app_architecture.pdf"
            pg = r.get("page") if r.get("page") is not None else "N/A"
            graph_docs.append("[Graph Source: {}, Page: {}]\n{}".format(src, pg, r["text"]))

    return {
        "triples": filtered_triples,
        "graph_docs": graph_docs,
    }


def answer_question(query: str) -> Dict[str, Any]:
    """Run Guardrailed Hybrid GraphRAG retrieval (Input Guard -> FAISS + BM25 + Rerank + 2-Hop AuraDB -> Output Guard)."""
    # 1. INPUT GUARDRAIL (blocks prompt injection & off-topic queries before retrieval)
    input_guard = run_input_guardrail(query)
    if not input_guard["passed"]:
        return {
            "answer": "I cannot find that information in the uploaded Spotify documents or knowledge graph.",
            "reranked_chunks": [],
            "graph_triples": [],
            "guardrails": {
                "input_guard": input_guard,
                "output_guard": {
                    "passed": True,
                    "rule": "SkippedDueToInputBlock",
                    "reason": "Blocked early at input guardrail.",
                },
            },
        }

    # 2. HYBRID RETRIEVAL (FAISS + BM25 + Cross-Encoder + 2-Hop AuraDB)
    candidate_docs = retrieve_vector_and_bm25(query, k=12)
    reranked_chunks = rerank_documents(query, candidate_docs, top_n=8, min_score=-5.0)
    auradb_data = retrieve_auradb_context(query, limit=30)

    graph_triples = auradb_data["triples"]
    graph_docs = auradb_data["graph_docs"]

    if not reranked_chunks and not graph_triples and not graph_docs:
        return {
            "answer": "I cannot find that information in the uploaded Spotify documents or knowledge graph.",
            "reranked_chunks": [],
            "graph_triples": [],
            "guardrails": {
                "input_guard": input_guard,
                "output_guard": {
                    "passed": True,
                    "rule": "EmptyRetrievalRefusal",
                    "reason": "No matching chunks or graph triples passed relevance filtering.",
                },
            },
        }

    formatted_chunks = []
    for c in reranked_chunks:
        header = "".format(
            c["source"], c["page"], c["rerank_score"]
        )
        formatted_chunks.append(header + "\n" + c["content"])

    vector_context_str = "\n\n".join(formatted_chunks) if formatted_chunks else "No matching document chunks found."
    graph_context_str = "\n".join(graph_triples) if graph_triples else "No matching knowledge graph relationships found."
    graph_docs_str = "\n\n".join(graph_docs) if graph_docs else "No additional graph-linked source chunks."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a technical assistant for Spotify features and engineering documentation. "
                "Provide a thorough, complete, and well-structured answer STRICTLY using ONLY the retrieved "
                "Vector/BM25 Document Context, Graph-Linked Source Chunks, and Neo4j AuraDB Knowledge Graph Relationships below.\n"
                "- Include ALL relevant components, sub-sections, tech stacks, routes, APIs, and details found across ALL provided chunks—do not summarize away or omit technical details.\n"
                "- Cite the exact source filename and page number from the context headers (e.g., [spotify_web_app_architecture.pdf, Page 3]). Never leave citations blank.\n"
                "- Combine details from both the Vector/BM25 chunks and the AuraDB Knowledge Graph relationships.\n"
                "- If the context covers only part of the question, answer the covered parts thoroughly and note what is missing. Only respond with 'I cannot find that information in the uploaded Spotify documents or knowledge graph.' if NONE of the question's topics appear in the retrieved contexts.\n"
                "- Do NOT use outside knowledge or invent details.",
            ),
            (
                "human",
                "### Vector + BM25 Reranked Document Context:\n{vector_context}\n\n"
                "### AuraDB Knowledge Graph Relationships:\n{graph_context}\n\n"
                "### AuraDB Graph-Linked Document Chunks:\n{graph_docs}\n\n"
                "### User Question:\n{question}",
            ),
        ]
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
    response = (prompt | llm).invoke(
        {
            "vector_context": vector_context_str,
            "graph_context": graph_context_str,
            "graph_docs": graph_docs_str,
            "question": query,
        }
    )

    # 3. OUTPUT GUARDRAIL (verifies strict grounding before sending response to user)
    output_guard = run_output_guardrail(response.content, reranked_chunks, graph_triples)
    final_answer = (
        response.content
        if output_guard["passed"]
        else "I cannot find that information in the uploaded Spotify documents or knowledge graph."
    )

    return {
        "answer": final_answer,
        "reranked_chunks": reranked_chunks,
        "graph_triples": graph_triples,
        "guardrails": {
            "input_guard": input_guard,
            "output_guard": output_guard,
        },
    }