import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Spotify Tech & Feature GraphRAG",
    page_icon="🎧",
    layout="wide",
)


def fetch_stats():
    try:
        res = requests.get(f"{API_BASE_URL}/stats", timeout=10)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        return None
    return None


# --- Sidebar: PDF Upload & Live Store Stats ---
with st.sidebar:
    st.title("🎧 Spotify Knowledge Base")
    st.caption("FAISS + BM25 Rerank + Neo4j AuraDB")

    st.subheader("1. Upload Spotify Tech PDFs")
    uploaded_files = st.file_uploader(
        "Select one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Ingest into Vector & AuraDB", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one PDF file first.")
        else:
            files_payload = [
                ("files", (f.name, f.getvalue(), "application/pdf"))
                for f in uploaded_files
            ]
            with st.spinner("Indexing chunks into FAISS/BM25 & extracting entities to AuraDB..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/upload",
                        files=files_payload,
                        timeout=300,
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.success(data.get("message", "Upload complete!"))
                        for item in data.get("files", []):
                            st.info(
                                f"**{item['filename']}**: {item['pages_processed']} pages, "
                                f"{item['chunks_added']} chunks, "
                                f"{item['nodes_extracted']} nodes, "
                                f"{item['relationships_extracted']} relations"
                            )
                    else:
                        st.error(f"Upload failed: {response.text}")
                except requests.RequestException as exc:
                    st.error(f"Cannot reach FastAPI backend: {exc}")

    st.divider()
    st.subheader("2. Live Store Metrics")
    if st.button("Refresh Stats", use_container_width=True):
        st.rerun()

    stats = fetch_stats()
    if stats:
        col1, col2 = st.columns(2)
        col1.metric("Indexed PDFs", stats.get("pdf_count", 0))
        col2.metric("Total Chunks", stats.get("total_chunks", 0))

        col3, col4 = st.columns(2)
        col3.metric("AuraDB Nodes", stats.get("auradb_nodes", 0))
        col4.metric("AuraDB Relations", stats.get("auradb_relationships", 0))

        if stats.get("uploaded_pdfs"):
            with st.expander("Uploaded PDF Files", expanded=True):
                for pdf_name in stats["uploaded_pdfs"]:
                    st.markdown(f"- `{pdf_name}`")
    else:
        st.error("FastAPI backend offline. Start Uvicorn on port 8000.")


# --- Main Chat Interface ---
st.title("Spotify Tech & Feature RAG Assistant")
st.markdown(
    "Ask questions grounded strictly in your uploaded Spotify PDFs using **FAISS Vector Search**, "
    "**BM25 Keyword Retrieval + Cross-Encoder Reranking**, and **Neo4j AuraDB Knowledge Graph**."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            triples = msg.get("graph_triples", [])
            chunks = msg.get("reranked_chunks", [])

            if triples:
                with st.expander(f"🕸️ AuraDB Knowledge Graph Triples ({len(triples)})"):
                    for triple in triples:
                        st.markdown(f"- `{triple}`")

            if chunks:
                with st.expander(f"📄 Top Reranked FAISS + BM25 Chunks ({len(chunks)})"):
                    for idx, chunk in enumerate(chunks, start=1):
                        st.markdown(
                            f"**{idx}. {chunk['source']} — Page {chunk['page']}** "
                            f"(Rerank Score: `{chunk['rerank_score']}`)"
                        )
                        st.caption(chunk["content"])

# Chat input
if prompt := st.chat_input("Ask about Spotify features, architecture, algorithms, or APIs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving from FAISS, BM25 Reranker & Neo4j AuraDB..."):
            try:
                res = requests.post(
                    f"{API_BASE_URL}/ask",
                    json={"question": prompt},
                    timeout=90,
                )
                if res.status_code == 200:
                    payload = res.json()
                    answer = payload["answer"]
                    triples = payload.get("graph_triples", [])
                    chunks = payload.get("reranked_chunks", [])

                    st.markdown(answer)

                    if triples:
                        with st.expander(f"🕸️ AuraDB Knowledge Graph Triples ({len(triples)})"):
                            for triple in triples:
                                st.markdown(f"- `{triple}`")

                    if chunks:
                        with st.expander(f"📄 Top Reranked FAISS + BM25 Chunks ({len(chunks)})"):
                            for idx, chunk in enumerate(chunks, start=1):
                                st.markdown(
                                    f"**{idx}. {chunk['source']} — Page {chunk['page']}** "
                                    f"(Rerank Score: `{chunk['rerank_score']}`)"
                                )
                                st.caption(chunk["content"])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "graph_triples": triples,
                            "reranked_chunks": chunks,
                        }
                    )
                else:
                    err_detail = res.json().get("detail", res.text)
                    st.error(f"Error: {err_detail}")
            except requests.RequestException as exc:
                st.error(f"Could not connect to FastAPI backend at {API_BASE_URL}: {exc}")