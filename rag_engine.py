from typing import Any, Dict, Generator, List
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langsmith import traceable

import config
from ingestion import get_vectorstore


@tool
def search_financial_knowledge_base(search_query: str) -> str:
    """Search the indexed financial reports, investor presentations, tables, charts, and earnings call transcripts."""
    return search_query


@traceable(name="retrieve_documents", run_type="retriever")
def retrieve_documents(query: str, k: int = config.TOP_K, max_distance: float = 1.15) -> List[Document]:
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)
    filtered = [doc for doc, score in results if score <= max_distance]
    return filtered if filtered else [doc for doc, _ in results[:3]]


@traceable(name="fetch_multimodal_assets", run_type="tool")
def fetch_multimodal_assets(docs: List[Document]) -> Dict[str, Any]:
    text_blocks: List[str] = []
    tables: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    seen_images = set()
    seen_tables = set()

    for doc in docs:
        meta = doc.metadata
        doc_type = meta.get("type", "text")
        source = meta.get("source", "unknown")
        page = meta.get("page", "N/A")
        sources.append({"source": source, "page": page, "type": doc_type})

        if doc_type == "image":
            img_path = meta.get("image_path")
            if img_path and img_path not in seen_images:
                seen_images.add(img_path)
                images.append(
                    {
                        "path": img_path,
                        "source": source,
                        "page": page,
                        "summary": doc.page_content,
                    }
                )
            text_blocks.append(f"[IMAGE - {source}, Page {page}]\n{doc.page_content}")

        elif doc_type == "table":
            raw_table = meta.get("raw_table", "")
            table_key = f"{source}_{page}_{meta.get('table_index', 0)}"
            if raw_table and table_key not in seen_tables:
                seen_tables.add(table_key)
                tables.append(
                    {
                        "markdown": raw_table,
                        "source": source,
                        "page": page,
                    }
                )
            text_blocks.append(f"[TABLE - {source}, Page {page}]\n{raw_table}")

        else:
            text_blocks.append(f"[TEXT - {source}, Page {page}]\n{doc.page_content}")

    return {
        "context": "\n\n---\n\n".join(text_blocks),
        "images": images,
        "tables": tables,
        "sources": sources,
    }


def _build_history_messages(chat_history: List[Dict[str, str]]) -> List[Any]:
    messages: List[Any] = []
    for msg in chat_history[-6:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    return messages


@traceable(name="agent_decide_action", run_type="llm")
def agent_decide_action(query: str, chat_history: List[Dict[str, str]]) -> AIMessage:
    llm = ChatGroq(
        model=config.GROQ_TEXT_MODEL,
        temperature=0,
        reasoning_format="parsed",
        reasoning_effort="low",
    ).bind_tools([search_financial_knowledge_base])

    system_prompt = (
        "You are an Enterprise Financial & Earnings Intelligence Assistant. "
        "First understand what the user is saying. "
        "If the user is greeting you, making small talk, or asking what you can do, reply directly and warmly without calling any tool. "
        "If the user asks any question about companies, financials, earnings calls, revenue, margins, tables, charts, or documents, "
        "call the `search_financial_knowledge_base` tool with a clear, targeted search query."
    )

    messages = [SystemMessage(content=system_prompt)] + _build_history_messages(chat_history) + [HumanMessage(content=query)]
    return llm.invoke(messages)


@traceable(name="stream_grounded_response", run_type="llm")
def stream_grounded_response(
    query: str,
    chat_history: List[Dict[str, str]],
    context: str,
) -> Generator[Dict[str, str], None, None]:
    llm = ChatGroq(
        model=config.GROQ_TEXT_MODEL,
        temperature=0,
        reasoning_format="parsed",
        reasoning_effort="low",
    )

    system_prompt = (
        "You are an Enterprise Financial & Earnings Intelligence Assistant. "
        "Answer strictly using the provided retrieved context (text, financial tables, and chart descriptions). "
        "Do NOT attempt to call any tools. "
        "Always cite the document name and page number inline, e.g., [ir-presentation.pdf, Page 10]. "
        "Formatting rules: "
        "1. Never use HTML tags like <br>. "
        "2. Keep Markdown table cells short (under 15 words per cell) — use bullet points below the table for detailed explanations. "
        "3. Write currency as 'USD 20.4 bn' instead of using dollar signs. "
        "If the context does not contain the answer, clearly state that the information is not available in the indexed documents."
    )

    user_prompt = f"Retrieved Context:\n{context}\n\nUser Question:\n{query}"

    messages = (
        [SystemMessage(content=system_prompt)]
        + _build_history_messages(chat_history)
        + [HumanMessage(content=user_prompt)]
    )

    for chunk in llm.stream(messages):
        reasoning_delta = chunk.additional_kwargs.get("reasoning_content")
        if reasoning_delta:
            yield {"type": "thinking", "delta": reasoning_delta}
        if chunk.content:
            yield {"type": "answer", "delta": chunk.content}


@traceable(name="run_agentic_rag_stream", run_type="chain")
def run_agentic_rag_stream(
    query: str,
    chat_history: List[Dict[str, str]],
) -> Generator[Dict[str, Any], None, None]:
    yield {"type": "step", "text": "Analyzing your query..."}
    decision = agent_decide_action(query=query, chat_history=chat_history)

    initial_reasoning = decision.additional_kwargs.get("reasoning_content")
    if initial_reasoning:
        yield {"type": "thinking", "delta": initial_reasoning + "\n\n"}

    if not decision.tool_calls:
        yield {"type": "step", "text": "No document search needed. Responding directly."}
        yield {"type": "answer", "delta": decision.content}
        yield {"type": "assets", "images": [], "tables": [], "sources": []}
        return

    tool_call = decision.tool_calls[0]
    search_query = tool_call["args"].get("search_query", query)
    yield {"type": "step", "text": f"Searching knowledge base for: `{search_query}`"}

    docs = retrieve_documents(query=search_query)
    yield {"type": "step", "text": f"Retrieved {len(docs)} relevant chunks. Extracting tables & diagrams..."}

    assets = fetch_multimodal_assets(docs=docs)
    yield {
        "type": "step",
        "text": f"Found {len(assets['images'])} diagram(s) and {len(assets['tables'])} table(s). Generating answer...",
    }

    for event in stream_grounded_response(
        query=query,
        chat_history=chat_history,
        context=assets["context"],
    ):
        yield event

    yield {
        "type": "assets",
        "images": assets["images"],
        "tables": assets["tables"],
        "sources": assets["sources"],
    }