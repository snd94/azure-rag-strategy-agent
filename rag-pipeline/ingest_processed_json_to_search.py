"""Ingest parsed JSON files from Blob processed/ prefix into Azure AI Search.

Hybrid ingestion:
- keyword/full text (content/chunk)
- semantic ranking (semantic-config)
- vector search (embedding field + vector profile)

Required environment variables:
- AZURE_STORAGE_CONNECTION_STRING
- AZURE_STORAGE_CONTAINER_NAME
- AZURE_AI_SEARCH_ENDPOINT_DI
- AZURE_AI_SEARCH_API_KEY_DI
- AZURE_OPENAI_ENDPOINT
- AZURE_OPENAI_API_KEY
- AZURE_OPENAI_EMBEDDING_DEPLOYMENT

Optional environment variables:
- AZURE_AI_SEARCH_INDEX_NAME (default: rag-index)
- PROCESSED_PREFIX (default: processed/)
- CHUNK_SIZE (default: 1800)
- CHUNK_OVERLAP (default: 250)
- SEARCH_UPLOAD_BATCH_SIZE (default: 500)
- EMBEDDING_DIMENSIONS (default: 3072)
- EMBEDDING_BATCH_SIZE (default: 16)
- AZURE_OPENAI_API_VERSION (default: 2024-02-01)
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Iterable

import requests
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    HnswAlgorithmConfiguration,
    SearchField,
    SearchIndex,
    SearchableField,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv

load_dotenv(override=False)


@dataclass
class Settings:
    storage_connection_string: str
    container_name: str
    search_endpoint: str
    search_api_key: str
    index_name: str
    processed_prefix: str
    chunk_size: int
    chunk_overlap: int
    batch_size: int
    openai_endpoint: str
    openai_api_key: str
    embedding_deployment: str
    embedding_dimensions: int
    embedding_batch_size: int
    openai_api_version: str


def get_settings() -> Settings:
    return Settings(
        storage_connection_string=os.environ["AZURE_STORAGE_CONNECTION_STRING"],
        container_name=os.environ["AZURE_STORAGE_CONTAINER_NAME"].strip().lower(),
        search_endpoint=os.environ["AZURE_AI_SEARCH_ENDPOINT_DI"].rstrip("/"),
        search_api_key=os.environ["AZURE_AI_SEARCH_API_KEY_DI"],
        index_name=os.getenv("AZURE_AI_SEARCH_INDEX_NAME", "rag-index").strip(),
        processed_prefix=os.getenv("PROCESSED_PREFIX", "processed/").strip(),
        chunk_size=max(200, int(os.getenv("CHUNK_SIZE", "1800"))),
        chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP", "250"))),
        batch_size=max(1, int(os.getenv("SEARCH_UPLOAD_BATCH_SIZE", "500"))),
        openai_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/"),
        openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],
        embedding_deployment=os.getenv(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"
        ).strip(),
        embedding_dimensions=max(1, int(os.getenv("EMBEDDING_DIMENSIONS", "3072"))),
        embedding_batch_size=max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01").strip(),
    )


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def iter_processed_json_blobs(container_client: Any, prefix: str) -> Iterable[str]:
    for blob in container_client.list_blobs(name_starts_with=prefix):
        if blob.name.lower().endswith(".json"):
            yield blob.name


def load_blob_json(container_client: Any, blob_name: str) -> dict[str, Any]:
    raw = container_client.download_blob(blob_name).readall()
    return json.loads(raw.decode("utf-8"))


def get_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    if not texts:
        return []

    url = (
        f"{settings.openai_endpoint}/openai/deployments/"
        f"{settings.embedding_deployment}/embeddings"
    )
    headers = {
        "api-key": settings.openai_api_key,
        "Content-Type": "application/json",
    }
    payload = {"input": texts}
    resp = requests.post(
        url,
        params={"api-version": settings.openai_api_version},
        headers=headers,
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()

    data = resp.json().get("data", [])
    # Ensure stable order by index from API response.
    data_sorted = sorted(data, key=lambda x: x["index"])
    return [row["embedding"] for row in data_sorted]


def make_chunk_document(
    source_blob: str, chunk_idx: int, chunk: str, embedding: list[float]
) -> dict[str, Any]:
    key_seed = f"{source_blob}::{chunk_idx}"
    doc_id = hashlib.sha1(key_seed.encode("utf-8")).hexdigest()
    return {
        "id": doc_id,
        "content": chunk,
        "chunk": chunk,
        "embedding": embedding,
    }


def upload_batches(
    search_client: SearchClient, docs: list[dict[str, Any]], batch_size: int
) -> int:
    uploaded = 0
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        results = search_client.upload_documents(documents=batch)
        failed = [r for r in results if not r.succeeded]
        if failed:
            first = failed[0]
            raise RuntimeError(
                f"Upload failed for key={first.key}, error={first.error_message}"
            )
        uploaded += len(batch)
    return uploaded


def _build_hybrid_index(index_name: str, settings: Settings) -> SearchIndex:
    return SearchIndex(
        name=index_name,
        fields=[
            SimpleField(name="id", type="Edm.String", key=True),
            SearchableField(name="content", type="Edm.String"),
            SearchableField(name="chunk", type="Edm.String"),
            SearchField(
                name="embedding",
                type="Collection(Edm.Single)",
                searchable=True,
                hidden=True,
                vector_search_dimensions=settings.embedding_dimensions,
                vector_search_profile_name="vector-profile",
            ),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[
                VectorSearchProfile(
                    name="vector-profile",
                    algorithm_configuration_name="hnsw",
                    vectorizer_name="openai-vectorizer",
                )
            ],
            vectorizers=[
                AzureOpenAIVectorizer(
                    vectorizer_name="openai-vectorizer",
                    parameters=AzureOpenAIVectorizerParameters(
                        resource_url=settings.openai_endpoint,
                        api_key=settings.openai_api_key,
                        deployment_name=settings.embedding_deployment,
                        model_name="text-embedding-3-large",
                    ),
                )
            ],
        ),
        semantic_search=SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name="semantic-config",
                    prioritized_fields=SemanticPrioritizedFields(
                        content_fields=[SemanticField(field_name="content")]
                    ),
                )
            ]
        ),
    )


def ensure_index(
    index_client: SearchIndexClient, index_name: str, settings: Settings
) -> None:
    try:
        existing = index_client.get_index(index_name)
        field_names = {f.name for f in existing.fields}
        if "embedding" in field_names:
            return
        # Upgrade an existing non-vector index to hybrid.
        index_client.create_or_update_index(_build_hybrid_index(index_name, settings))
        print(f"Updated existing index '{index_name}' to hybrid schema.")
        return
    except ResourceNotFoundError:
        pass

    index_client.create_index(_build_hybrid_index(index_name, settings))
    print(f"Created missing hybrid index '{index_name}'.")


def main() -> None:
    settings = get_settings()

    index_client = SearchIndexClient(
        endpoint=settings.search_endpoint,
        credential=AzureKeyCredential(settings.search_api_key),
    )
    ensure_index(index_client, settings.index_name, settings)

    blob_service = BlobServiceClient.from_connection_string(
        settings.storage_connection_string
    )
    container_client = blob_service.get_container_client(settings.container_name)

    search_client = SearchClient(
        endpoint=settings.search_endpoint,
        index_name=settings.index_name,
        credential=AzureKeyCredential(settings.search_api_key),
    )

    all_docs: list[dict[str, Any]] = []
    json_blob_count = 0

    for blob_name in iter_processed_json_blobs(
        container_client, settings.processed_prefix
    ):
        json_blob_count += 1
        payload = load_blob_json(container_client, blob_name)

        source_blob = str(payload.get("source_blob") or blob_name)
        full_text = str(payload.get("full_text") or "")
        if not full_text.strip():
            continue

        chunks = chunk_text(full_text, settings.chunk_size, settings.chunk_overlap)

        for i in range(0, len(chunks), settings.embedding_batch_size):
            chunk_batch = chunks[i : i + settings.embedding_batch_size]
            vector_batch = get_embeddings(chunk_batch, settings)
            for j, (chunk, emb) in enumerate(zip(chunk_batch, vector_batch)):
                chunk_idx = i + j
                all_docs.append(make_chunk_document(source_blob, chunk_idx, chunk, emb))

    if not all_docs:
        print(f"No searchable chunks found under prefix '{settings.processed_prefix}'.")
        return

    uploaded = upload_batches(search_client, all_docs, settings.batch_size)
    print(
        "Hybrid ingestion complete: "
        f"json_files={json_blob_count}, chunks_uploaded={uploaded}, "
        f"index='{settings.index_name}'."
    )


if __name__ == "__main__":
    main()
