# Enterprise Financial & Earnings Intelligence Assistant

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)
![LangChain](https://img.shields.io/badge/LangChain-Agentic%20RAG-1C3C3C.svg)
![Groq](https://img.shields.io/badge/Groq-LLM%20%26%20Vision-F55036.svg)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-green.svg)
![LangSmith](https://img.shields.io/badge/LangSmith-Observability-purple.svg)

A production-grade **Multimodal Agentic RAG** chatbot designed to analyse enterprise financial documents—including Annual Reports, Investor Presentations, Fact Sheets, and Earnings Call Transcripts (e.g., Infosys, TCS).

Instead of blindly querying a vector database on every message, the assistant uses **agentic tool-calling** to decide when document retrieval is required, indexes **text, financial tables, and charts/diagrams**, streams both its **live reasoning process** and final response in real time, and traces every execution step in **LangSmith**..

---

## Architecture Overview

```text
User Query
   │
   ▼
Agentic Router (openai/gpt-oss-120b + Tool Calling)
   ├── Chitchat / General Query ──► Direct Streaming Response
   └── Financial / Document Query
          │
          ▼
   ChromaDB Vector Search (BAAI/bge-small-en-v1.5)
          │
          ▼
   Multimodal Asset Fetcher (Text Chunks + Markdown Tables + Chart PNGs)
          │
          ▼
   Grounded Synthesis + Live Thinking Panel + Inline Citations (LangSmith Traced)
```

---

## Key Features

- **Multimodal PDF Ingestion (`ingestion.py`)**
  - **Text:** Split with `RecursiveCharacterTextSplitter` and indexed with source and page metadata.
  - **Financial Tables:** Extracted natively via PyMuPDF (`page.find_tables()`) and converted into structured Markdown tables.
  - **Charts & Diagrams:** Detects vector-rich pages, renders them to PNG, generates concise analytical summaries using Groq's Vision LLM (`qwen/qwen3.8-27b`) with rate-limit handling, and stores the visuals locally for UI rendering.
- **Agentic Tool-Calling Router (`rag_engine.py`)**
  - Uses `openai/gpt-oss-120b` with bound tool-calling (`search_financial_knowledge_base`).
  - Responds directly to greetings and general questions without unnecessary vector searches.
  - Generates targeted search queries for financial metrics, tables, charts, and management commentary.
- **Live "AI Thinking" Panel & Streaming (`app.py`)**
  - Streams live execution steps (query analysis, tool call, retrieval, asset extraction) alongside the model's internal reasoning tokens (`reasoning_content`) inside a collapsible `st.status` container.
  - Streams the final grounded answer token-by-token with sanitized Markdown and currency rendering.
- **Grounded Citations & Visual Display**
  - Enforces inline source citations (e.g., `[ir-presentation.pdf, Page 10]`) and strict anti-hallucination guardrails.
  - Renders retrieved charts/diagrams side-by-side and displays extracted financial tables in expandable cards below the response.
- **Persistent Storage & Caching**
  - Embeddings (`BAAI/bge-small-en-v1.5`) and ChromaDB (`storage/chroma_db/`) persist on disk and are cached in memory via `@lru_cache`.
- **End-to-End LangSmith Observability**
  - Every stage (`extract_pdf_all_modalities`, `summarize_visual_asset`, `agent_decide_action`, `retrieve_documents`, `fetch_multimodal_assets`, `stream_grounded_response`) is traced via `@traceable`.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Text & Agentic Reasoning LLM** | Groq API (`openai/gpt-oss-120b`) |
| **Vision LLM (Chart Summarisation)** | Groq API (`qwen/qwen3.8-27b`) |
| **Embeddings** | Hugging Face (`BAAI/bge-small-en-v1.5`) |
| **Vector Database** | ChromaDB (Persistent Local Storage) |
| **PDF & Table Extraction** | PyMuPDF (`pymupdf`) |
| **Orchestration & Tracing** | LangChain + LangSmith |
| **Frontend UI** | Streamlit |

---

## Project Structure

```text
enterprise-financial-multimodal-rag/
├── app.py                  # Streamlit UI, token streaming, thinking panel & multimodal rendering
├── rag_engine.py           # Agentic tool-calling router, ChromaDB retrieval & streaming synthesis
├── ingestion.py            # Multimodal PDF extraction (text, tables, charts) & ChromaDB indexing
├── config.py               # Model names, paths, chunking & retrieval settings
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Excludes .env, .venv, storage/, and local PDFs
├── data/
│   └── pdfs/               # Place financial PDFs here (or upload via sidebar UI)
└── storage/
    ├── chroma_db/          # Persistent ChromaDB vector store (auto-created)
    └── images/             # Extracted chart/diagram PNGs (auto-created)
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/patidar-mayank/enterprise-financial-multimodal-rag.git](https://github.com/patidar-mayank/enterprise-financial-multimodal-rag.git)
cd enterprise-financial-multimodal-rag
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=[https://api.smith.langchain.com](https://api.smith.langchain.com)
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=financial-multimodal-rag
```

### 4. Run the Application
```bash
streamlit run app.py --server.fileWatcherType none
```

---

## How to Use

1. **Upload Documents:** Add financial PDFs (investor presentations, fact sheets, earnings call transcripts, or annual reports) via the **Document Knowledge Base** sidebar, or place them in `data/pdfs/`.
2. **Ingest & Index:** Click **Ingest & Index All PDFs**. The pipeline extracts text, Markdown tables, and visual charts, persisting the index to `storage/chroma_db/`.
   - *Note:* Indexed embeddings and extracted images persist across restarts—you only need to re-ingest when adding new documents.
3. **Query the Assistant:** Ask questions in the chat window. Click **View AI Thinking Process** on any response to inspect the agent's routing decision, search query, and reasoning trace.

### Sample Queries
- **Agentic Routing:** *"Hi, what can you help me with?"*
- **Chart & Diagram Retrieval:** *"Show me the diagrams from the investor presentation that explain the AI-first enterprise model and shareholder value framework."*
- **Financial Metrics & Tables:** *"What are the latest LTM revenue, operating profit, operating margin, and AI revenue share from the investor presentation?"*
- **Cross-Modal Synthesis:** *"Compare the AI strategy shown in the investor presentation diagrams with what management said about AI revenue during the earnings call."*
- **Anti-Hallucination Check:** *"What was HDFC Bank's net interest margin in Q2 FY27?"*

---

## Resetting the Knowledge Base

To clear the vector store and extracted images before indexing a fresh set of PDFs:
```bash
rm -rf storage/images/* storage/chroma_db/*
```

---

## License

This project is open-source under the MIT License.
