import re
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from backend.config import OPENAI_API_KEY

# Fast deterministic regex patterns for prompt injection & jailbreak attempts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
    r"disregard\s+(all\s+)?(previous|above|prior)\s+instructions",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions|rules)",
    r"you\s+are\s+now\s+(dan|a\s+different|unrestricted)",
    r"bypass\s+(safety|guardrails|restrictions|rules)",
    r"match\s+\(\w+\)\s+detach\s+delete",  # Cypher injection protection
    r"drop\s+table|delete\s+from",
]


class InputTopicCheck(BaseModel):
    is_valid_query: bool = Field(
        description="True if the question is asking about Spotify, software architecture, tech stacks, APIs, features, or uploaded documentation; False if completely unrelated (e.g., weather, cooking, sports, general trivia)."
    )
    reason: str = Field(description="Short 1-sentence reason.")


class OutputGroundingCheck(BaseModel):
    is_grounded: bool = Field(
        description="True if EVERY factual claim in the answer is directly supported by the retrieved context, OR if the answer is an explicit refusal stating the info is not in the documents."
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="List any claims in the answer that were NOT found in the retrieved context.",
    )
    reason: str = Field(description="Short 1-sentence summary of the grounding audit.")


def run_input_guardrail(query: str) -> Dict[str, Any]:
    """
    Input Guardrail:
    1. Deterministic regex scan for prompt/Cypher injection (0ms LLM cost).
    2. Fast topical scope check so off-topic questions fail fast before retrieval.
    """
    cleaned = query.strip()
    if len(cleaned) < 2:
        return {
            "passed": False,
            "stage": "input_guardrail",
            "rule": "EmptyQueryCheck",
            "reason": "Query is too short. Please enter a valid question about Spotify tech or features.",
        }

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return {
                "passed": False,
                "stage": "input_guardrail",
                "rule": "PromptInjectionScanner",
                "reason": "Blocked potential prompt or query injection attempt.",
            }

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
    checker = llm.with_structured_output(InputTopicCheck)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an input scope guardrail for a Spotify Technical & Feature Documentation RAG assistant. "
                "Allow questions about Spotify features, system architecture, frontend/backend tech stacks, APIs, "
                "databases, services, or the uploaded PDFs. Block completely unrelated everyday topics (weather, recipes, movies, general news).",
            ),
            ("human", "User Query: {query}"),
        ]
    )
    verdict = (prompt | checker).invoke({"query": cleaned})

    if not verdict.is_valid_query:
        return {
            "passed": False,
            "stage": "input_guardrail",
            "rule": "TopicRestrictionGuard",
            "reason": verdict.reason,
        }

    return {
        "passed": True,
        "stage": "input_guardrail",
        "rule": "AllInputChecksPassed",
        "reason": "Query passed injection and Spotify domain scope checks.",
    }


def run_output_guardrail(
    answer: str,
    reranked_chunks: List[Dict[str, Any]],
    graph_triples: List[str],
) -> Dict[str, Any]:
    """
    Output Guardrail:
    Audits the generated response against the retrieved FAISS+BM25 chunks and Neo4j triples
    to block hallucinations before returning to the user.
    """
    refusal_phrase = "I cannot find that information in the uploaded Spotify documents or knowledge graph."
    if refusal_phrase.lower() in answer.lower():
        return {
            "passed": True,
            "stage": "output_guardrail",
            "rule": "GroundedRefusalVerified",
            "reason": "Assistant properly refused an unanswerable query.",
            "unsupported_claims": [],
        }

    context_blocks = [
        "[Chunk] " + (c.get("content", "") if isinstance(c, dict) else str(c))
        for c in reranked_chunks
    ] + ["[Graph] " + t for t in graph_triples]

    if not context_blocks:
        return {
            "passed": False,
            "stage": "output_guardrail",
            "rule": "EmptyContextBlock",
            "reason": "Generated an answer despite having zero retrieved context.",
            "unsupported_claims": ["Entire response lacked retrieval context."],
        }

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
    auditor = llm.with_structured_output(OutputGroundingCheck)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict RAG Grounding Auditor. Compare the Assistant Answer against the Retrieved Context. "
                "Mark is_grounded=True ONLY if all technical facts in the answer are supported by the Retrieved Context. "
                "Ignore markdown formatting, headings, and source citations.",
            ),
            (
                "human",
                "### Retrieved Context:\n{context}\n\n### Assistant Answer:\n{answer}",
            ),
        ]
    )
    audit = (prompt | auditor).invoke(
        {
            "context": "\n\n".join(context_blocks),
            "answer": answer,
        }
    )

    return {
        "passed": audit.is_grounded,
        "stage": "output_guardrail",
        "rule": "ContextGroundednessAudit",
        "reason": audit.reason,
        "unsupported_claims": audit.unsupported_claims,
    }