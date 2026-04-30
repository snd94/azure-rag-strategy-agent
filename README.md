# Data Ingestion Pipeline + Microsoft Agent Framework (MAF) Strategy Agent

This repository contains a Python application that combines two pieces:

1. A **RAG ingestion pipeline** (`rag-pipeline/`) that turns raw documents in
   Azure Blob Storage into a hybrid (keyword + semantic + vector) index in
   Azure AI Search.
2. **Strategy agents** (`strategy_agents/`) built with the Microsoft Agent
   Framework (MAF) on top of Azure AI Foundry, which answer questions grounded
   in that index.

```
Blob Storage (raw docs)
        │
        ▼
Document Intelligence Extractor  ──►  processed/*.json (Blob)
        │
        ▼
Ingest to Azure AI Search        ──►  rag-index (hybrid: text + semantic + vector)
        │
        ▼
Foundry Strategy Agent (MAF)     ──►  FastAPI / CLI chat
```

---

## 1. `rag-pipeline/` — what it does

The main intent of this folder is to **build an end-to-end Retrieval-Augmented
Generation (RAG) data plane on Azure**: take unstructured documents (PDF,
PPTX, DOCX, images, etc.) sitting in Azure Blob Storage and make them
searchable through both classical keyword and vector similarity.

| File                                                                                               | Purpose                                                                                                                                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [rag-pipeline/document_intelligence_extractor.py](rag-pipeline/document_intelligence_extractor.py) | Reads each blob from the source container, runs **Azure AI Document Intelligence** (`prebuilt-layout` by default) to extract text, pages, tables, key/value pairs and styles, then writes a structured JSON back to the same container under the `processed/` prefix.                                                                              |
| [rag-pipeline/ingest_processed_json_to_search.py](rag-pipeline/ingest_processed_json_to_search.py) | Reads every `processed/*.json`, chunks the `full_text`, calls **Azure OpenAI** (`text-embedding-3-large`, 3072 dims) to embed each chunk, then uploads the chunks + vectors to an **Azure AI Search** hybrid index (`rag-index`) that supports keyword search, semantic ranking and vector search. Creates or upgrades the index schema if needed. |
| [rag-pipeline/azure_ai_search_rag_setup.py](rag-pipeline/azure_ai_search_rag_setup.py)             | One-shot bootstrap script that provisions the same Azure AI Search resources (data source, index with vector + semantic config, skillset with split + embedding skills, indexer) declaratively. Useful as an alternative to the Python-driven ingestion above.                                                                                     |

### Typical run order

```bash
# 1. (One time) provision Search resources, OR rely on ensure_index() in step 3.
python rag-pipeline/azure_ai_search_rag_setup.py

# 2. Extract structured JSON from every blob into processed/.
python rag-pipeline/document_intelligence_extractor.py

# 3. Chunk + embed + upload into the hybrid Azure AI Search index.
python rag-pipeline/ingest_processed_json_to_search.py
```

---

## 2. `strategy_agents/` — what it does

The main intent of this folder is to **expose the indexed knowledge through
Microsoft Agent Framework agents hosted on Azure AI Foundry**, so users can
chat with the documents instead of writing search queries.

| File                                                                                       | Purpose                                                                                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [strategy_agents/branching_strategy_agent.py](strategy_agents/branching_strategy_agent.py) | A FastAPI service (default port `8896`) that hosts a MAF `Agent` backed by `FoundryChatClient`. The agent is wired with a custom `ai_search` tool that queries the `rag-index` in Azure AI Search and is instructed to act as a **branching strategy expert** answering only from retrieved content (e.g. a Branching Strategy PPT/PDF). Exposes `POST /strategy` and `GET /healthz`. |
| [strategy_agents/foundry_agent.py](strategy_agents/foundry_agent.py)                       | A CLI client that connects to an **already-deployed Foundry agent** (default name `mcc-strategy`) via `FoundryAgent` and streams a conversational chat loop in the terminal. Useful for ad-hoc testing of an agent that lives in the Foundry project.                                                                                                                                 |

### Run the agents

```bash
# HTTP agent (FastAPI on http://127.0.0.1:8896)
python strategy_agents/branching_strategy_agent.py

# CLI client against an existing Foundry agent
python strategy_agents/foundry_agent.py
```

Example call to the HTTP agent:

```bash
curl -X POST http://127.0.0.1:8896/strategy \
  -H "Content-Type: application/json" \
  -d '{"message": "When should I prefer trunk-based development over Git Flow?"}'
```

---

## Setup

### Prerequisites

- Python 3.10+
- Azure CLI (`az login`) — used by `AzureCliCredential` for the Foundry agents
- Azure resources:
  - Azure Storage account + container with source documents
  - Azure AI Document Intelligence resource
  - Azure AI Search service
  - Azure OpenAI with a `text-embedding-3-large` deployment
  - Azure AI Foundry project with a chat model deployment

### Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

> Never commit `.env` or real keys. Rotate any credentials that were ever
> committed to source control.

---

## Project layout

```
Data_Ingestion_Pipeline_MAF_Agent/
├── README.md
├── requirements.txt
├── .env.example
├── rag-pipeline/
│   ├── azure_ai_search_rag_setup.py
│   ├── document_intelligence_extractor.py
│   └── ingest_processed_json_to_search.py
└── strategy_agents/
    ├── branching_strategy_agent.py
    └── foundry_agent.py
```
