from pathlib import Path
import streamlit as st

import config
from ingestion import ingest_pdfs
from rag_engine import run_agentic_rag_stream

st.set_page_config(
    page_title="Financial & Earnings Intelligence RAG",
    layout="wide",
)

st.title("Enterprise Financial & Earnings Intelligence Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Financial PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for file in uploaded_files:
            save_path = config.PDF_DIR / file.name
            with open(save_path, "wb") as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to data/pdfs/")

    pdf_files = sorted(config.PDF_DIR.glob("*.pdf"))
    st.write(f"Files ready in `data/pdfs/`: **{len(pdf_files)}**")
    for pdf in pdf_files:
        st.caption(f"• {pdf.name}")

    if st.button("Ingest & Index All PDFs", type="primary", width="stretch"):
        if not pdf_files:
            st.warning("No PDFs found in data/pdfs/.")
        else:
            with st.spinner("Extracting text, tables, and diagrams..."):
                total_chunks = ingest_pdfs(pdf_files)
            st.success(f"Indexed {total_chunks} multimodal chunks.")

    if st.button("Clear Chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


def clean_markdown(text: str) -> str:
    return (
        text.replace("<br>", " ")
        .replace("<br/>", " ")
        .replace("<br />", " ")
        .replace("$", r"\$")
    )


def render_multimodal_extras(images, tables):
    if images:
        st.markdown("**Retrieved Diagrams & Images**")
        cols = st.columns(min(len(images), 2))
        for idx, img in enumerate(images):
            img_path = Path(img["path"])
            if img_path.exists():
                with cols[idx % 2]:
                    st.image(
                        str(img_path),
                        caption=f"{img['source']} — Page {img['page']}",
                        width="stretch",
                    )

    if tables:
        st.markdown("**Retrieved Financial Tables**")
        for tbl in tables:
            with st.expander(f"Table: {tbl['source']} (Page {tbl['page']})", expanded=True):
                st.markdown(tbl["markdown"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("thinking"):
            with st.expander("View AI Thinking Process", expanded=False):
                st.markdown(msg["thinking"])
        st.markdown(clean_markdown(msg["content"]) if msg["role"] == "assistant" else msg["content"])
        if msg["role"] == "assistant":
            render_multimodal_extras(msg.get("images", []), msg.get("tables", []))

if prompt := st.chat_input("Ask about revenue, margins, balance sheet tables, or charts..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        thinking_log = ""
        full_answer = ""
        images = []
        tables = []

        status_container = st.container()
        answer_placeholder = st.empty()

        with status_container:
            with st.status("Thinking...", expanded=True) as status:
                steps_placeholder = st.empty()
                thinking_placeholder = st.empty()
                steps: list[str] = []

                for event in run_agentic_rag_stream(query=prompt, chat_history=history):
                    if event["type"] == "step":
                        steps.append(f"- {event['text']}")
                        steps_placeholder.markdown("\n".join(steps))
                    elif event["type"] == "thinking":
                        thinking_log += event["delta"]
                        thinking_placeholder.markdown(f"*{thinking_log}*")
                    elif event["type"] == "answer":
                        full_answer += event["delta"]
                        answer_placeholder.markdown(clean_markdown(full_answer) + "▌")
                    elif event["type"] == "assets":
                        images = event["images"]
                        tables = event["tables"]

                status.update(label="Thought process complete", state="complete", expanded=False)

        answer_placeholder.markdown(clean_markdown(full_answer))
        render_multimodal_extras(images, tables)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_answer,
            "thinking": thinking_log,
            "images": images,
            "tables": tables,
        }
    )