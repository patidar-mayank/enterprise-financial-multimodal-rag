import base64
import hashlib
import time
from functools import lru_cache
from pathlib import Path
from typing import List
import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.HF_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name="financial_multimodal_rag",
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )


def _encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@traceable(name="summarize_visual_asset", run_type="llm")
def summarize_image(image_path: Path, vision_llm: ChatGroq) -> str:
    b64 = _encode_image(image_path)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Concisely summarize any financial chart, graph, or diagram on this page "
                    "in under 120 words, including key numbers, percentages, and labels. "
                    "If there is no chart or diagram, reply only: NO_VISUAL"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            },
        ]
    )
    response = vision_llm.invoke([message])
    return response.content.strip()


def _table_to_markdown(table: List[List[str]]) -> str:
    cleaned = [
        [str(cell).replace("\n", " ").strip() if cell is not None else "" for cell in row]
        for row in table
        if any(cell is not None and str(cell).strip() for cell in row)
    ]
    if len(cleaned) < 2:
        return ""
    header = "| " + " | ".join(cleaned[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(cleaned[0])) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in cleaned[1:]]
    return "\n".join([header, separator] + rows)


@traceable(name="extract_pdf_all_modalities", run_type="tool")
def extract_pdf_content(
    pdf_path: Path,
    vision_llm: ChatGroq,
    max_vision_calls: int = 5,
    max_pages: int = 40,
) -> List[Document]:
    docs: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    doc = pymupdf.open(pdf_path)
    total_pages = min(len(doc), max_pages)
    is_transcript = "transcript" in pdf_path.name.lower()
    vision_calls = 0

    print(f"Processing {pdf_path.name} ({total_pages}/{len(doc)} pages)...")

    for page_idx in range(total_pages):
        page = doc[page_idx]

        text = page.get_text("text").strip()
        if text:
            for chunk in splitter.split_text(text):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "type": "text",
                            "source": pdf_path.name,
                            "page": page_idx + 1,
                        },
                    )
                )

        try:
            tabs = page.find_tables()
            for t_idx, tab in enumerate(tabs.tables):
                md_table = _table_to_markdown(tab.extract())
                if md_table:
                    docs.append(
                        Document(
                            page_content=f"Financial Table from {pdf_path.name} (Page {page_idx + 1}):\n{md_table}",
                            metadata={
                                "type": "table",
                                "source": pdf_path.name,
                                "page": page_idx + 1,
                                "table_index": t_idx,
                                "raw_table": md_table,
                            },
                        )
                    )
        except Exception:
            pass

        if is_transcript or vision_calls >= max_vision_calls:
            continue

        has_vector_charts = len(page.get_drawings()) > 80
        if not has_vector_charts:
            continue

        pix = page.get_pixmap(dpi=110, alpha=False)
        img_bytes = pix.tobytes("png")
        img_hash = hashlib.md5(img_bytes).hexdigest()[:10]
        img_filename = f"{pdf_path.stem}_page_{page_idx + 1}_{img_hash}.png"
        img_path = config.IMAGE_DIR / img_filename
        with open(img_path, "wb") as f:
            f.write(img_bytes)

        if vision_calls > 0:
            time.sleep(15)

        vision_calls += 1
        try:
            summary = summarize_image(img_path, vision_llm)
            if "NO_VISUAL" in summary.upper():
                img_path.unlink(missing_ok=True)
                continue

            docs.append(
                Document(
                    page_content=f"Chart/Diagram from {pdf_path.name} (Page {page_idx + 1}):\n{summary}",
                    metadata={
                        "type": "image",
                        "source": pdf_path.name,
                        "page": page_idx + 1,
                        "image_path": str(img_path),
                    },
                )
            )
            print(f"  Indexed chart on page {page_idx + 1}")
        except Exception as e:
            print(f"  Vision skipped on page {page_idx + 1}: {e}")
            img_path.unlink(missing_ok=True)

    doc.close()
    print(f"Done {pdf_path.name}: {len(docs)} chunks extracted.")
    return docs


@traceable(name="ingest_pdf_pipeline", run_type="chain")
def ingest_pdfs(pdf_paths: List[Path]) -> int:
    vision_llm = ChatGroq(
        model=config.GROQ_VISION_MODEL,
        temperature=0,
        max_tokens=220,
        max_retries=1,
    )
    vectorstore = get_vectorstore()
    all_docs: List[Document] = []

    for pdf_path in pdf_paths:
        all_docs.extend(extract_pdf_content(pdf_path, vision_llm))

    if all_docs:
        print(f"Embedding {len(all_docs)} chunks into ChromaDB...")
        vectorstore.add_documents(all_docs)
        print("Ingestion complete.")
    return len(all_docs)