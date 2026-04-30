"""
Document Intelligence Extractor
================================
Pipeline:
    Blob (PDF / PPTX / DOCX / images / any DI-supported file)
        ↓
    Azure AI Document Intelligence  (prebuilt-layout by default)
        ↓
    Structured JSON  { text, pages, tables, key_value_pairs, styles }
        ↓
    Stored back to Blob  (same container, "processed/" virtual prefix)

Required environment variables:
    AZURE_STORAGE_CONNECTION_STRING   – Storage account connection string
    AZURE_STORAGE_CONTAINER_NAME      – Container that holds source files
    AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT  – e.g. https://<name>.cognitiveservices.azure.com/
    AZURE_DOCUMENT_INTELLIGENCE_KEY   – DI resource key

Optional environment variables:
    DI_MODEL_ID          – Document Intelligence model (default: prebuilt-layout)
                           Other built-ins: prebuilt-read, prebuilt-document
                           Custom: your trained model ID
    PROCESSED_PREFIX     – Virtual folder in blob for output (default: processed/)
    SOURCE_PREFIX        – Limit processing to blobs matching this prefix (default: "")
"""

from __future__ import annotations

import io
import json
import logging
import os
from typing import Any

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from azure.storage.blob import BlobServiceClient, ContentSettings
from dotenv import load_dotenv

load_dotenv(override=False)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# CONFIG  (loaded from environment variables)
# ------------------------------------------------------------------
STORAGE_CONN_STRING: str = os.environ["AZURE_STORAGE_CONNECTION_STRING"]
# Azure Blob container names must be lowercase; normalise here to avoid
# InvalidResourceName errors if the env var is set with mixed case.
CONTAINER_NAME: str = os.environ["AZURE_STORAGE_CONTAINER_NAME"].strip().lower()
DI_ENDPOINT: str = os.environ["AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT"]
DI_KEY: str = os.environ["AZURE_DOCUMENT_INTELLIGENCE_KEY"]

DI_MODEL_ID: str = os.getenv("DI_MODEL_ID", "prebuilt-layout")
PROCESSED_PREFIX: str = os.getenv("PROCESSED_PREFIX", "processed/")
SOURCE_PREFIX: str = os.getenv("SOURCE_PREFIX", "")


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------


def _make_di_client() -> DocumentIntelligenceClient:
    return DocumentIntelligenceClient(
        endpoint=DI_ENDPOINT,
        credential=AzureKeyCredential(DI_KEY),
    )


def _make_blob_client() -> BlobServiceClient:
    return BlobServiceClient.from_connection_string(STORAGE_CONN_STRING)


def _table_to_dict(table: Any) -> dict[str, Any]:
    """Convert a AnalyzedTable object to a plain dict for JSON serialisation."""
    cells = []
    for cell in table.cells or []:
        cells.append(
            {
                "row": cell.row_index,
                "col": cell.column_index,
                "row_span": cell.row_span,
                "col_span": cell.column_span,
                "kind": cell.kind,
                "content": cell.content,
            }
        )
    return {
        "row_count": table.row_count,
        "column_count": table.column_count,
        "cells": cells,
    }


def _page_to_dict(page: Any) -> dict[str, Any]:
    """Convert an AnalyzedPage object to a plain dict."""
    lines = [
        {"content": line.content, "polygon": line.polygon}
        for line in (page.lines or [])
    ]
    words = [
        {"content": word.content, "confidence": word.confidence}
        for word in (page.words or [])
    ]
    return {
        "page_number": page.page_number,
        "width": page.width,
        "height": page.height,
        "unit": page.unit,
        "angle": page.angle,
        "lines": lines,
        "words": words,
    }


def _kvp_to_dict(kv: Any) -> dict[str, Any]:
    """Convert a DocumentKeyValuePair to a plain dict."""
    return {
        "key": kv.key.content if kv.key else None,
        "value": kv.value.content if kv.value else None,
        "confidence": kv.confidence,
    }


# ------------------------------------------------------------------
# CORE EXTRACTION
# ------------------------------------------------------------------


def analyse_blob_with_document_intelligence(
    blob_name: str,
    blob_bytes: bytes,
    model_id: str = DI_MODEL_ID,
) -> dict[str, Any]:
    """
    Send a blob URL to Azure AI Document Intelligence and return
    a structured dict that includes:
        - full_text        : concatenated text of all pages
        - pages            : per-page lines, words, geometry
        - tables           : all tables with row/column/cell structure
        - key_value_pairs  : form fields (available in prebuilt-document / custom)
        - styles           : handwritten / printed style info
        - model_id         : model used
        - source_url       : original blob URL
    """
    di_client = _make_di_client()

    logger.info("Analysing %s with model '%s' …", blob_name, model_id)

    poller = di_client.begin_analyze_document(
        model_id=model_id,
        body=io.BytesIO(blob_bytes),
        output_content_format="markdown",  # richer text; falls back silently for older APIs
    )
    result = poller.result()

    pages = [_page_to_dict(p) for p in (result.pages or [])]
    tables = [_table_to_dict(t) for t in (result.tables or [])]
    kvps = [_kvp_to_dict(k) for k in (result.key_value_pairs or [])]
    styles = [
        {"is_handwritten": s.is_handwritten, "confidence": s.confidence}
        for s in (result.styles or [])
    ]

    structured: dict[str, Any] = {
        "model_id": model_id,
        "source_blob": blob_name,
        "full_text": result.content or "",
        "pages": pages,
        "tables": tables,
        "key_value_pairs": kvps,
        "styles": styles,
    }

    logger.info(
        "Extraction complete: %d page(s), %d table(s), %d KV pair(s).",
        len(pages),
        len(tables),
        len(kvps),
    )
    return structured


# ------------------------------------------------------------------
# BLOB STORAGE  – read source files, write JSON results
# ------------------------------------------------------------------


def list_source_blobs(
    container_client: Any,
    prefix: str = SOURCE_PREFIX,
) -> list[str]:
    """Return blob names under the given prefix, skipping already-processed output."""
    blob_names = []
    for blob in container_client.list_blobs(name_starts_with=prefix):
        name: str = blob.name
        # Skip blobs that are already processed output
        if name.startswith(PROCESSED_PREFIX):
            continue
        blob_names.append(name)
    return blob_names


def get_blob_sas_url(
    blob_service_client: BlobServiceClient,
    container_name: str,
    blob_name: str,
) -> str:
    """
    Build a URL Document Intelligence can reach.
    Uses the public URL – works when the container is public, or when
    the storage account allows service-to-service trusted access.

    For private containers, swap this for a short-lived SAS URL:
        from azure.storage.blob import generate_blob_sas, BlobSasPermissions
        from datetime import datetime, timedelta, timezone
        sas_token = generate_blob_sas(
            account_name=blob_service_client.account_name,
            container_name=container_name,
            blob_name=blob_name,
            account_key=blob_service_client.credential.account_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        return f"https://{blob_service_client.account_name}.blob.core.windows.net/{container_name}/{blob_name}?{sas_token}"
    """
    account_name = blob_service_client.account_name
    return f"https://{account_name}.blob.core.windows.net/{container_name}/{blob_name}"


def download_blob_bytes(container_client: Any, blob_name: str) -> bytes:
    """Download blob contents so Document Intelligence can analyse private files directly."""
    return container_client.download_blob(blob_name).readall()


def upload_json_result(
    container_client: Any,
    source_blob_name: str,
    payload: dict[str, Any],
    processed_prefix: str = PROCESSED_PREFIX,
) -> str:
    """Serialise payload to JSON and upload to <processed_prefix><source_blob_name>.json."""
    output_name = processed_prefix + source_blob_name + ".json"
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    container_client.upload_blob(
        name=output_name,
        data=data.encode("utf-8"),
        overwrite=True,
        content_settings=ContentSettings(content_type="application/json"),
    )
    logger.info("Uploaded structured JSON → %s", output_name)
    return output_name


# ------------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------------


def run_pipeline(
    model_id: str = DI_MODEL_ID,
    source_prefix: str = SOURCE_PREFIX,
) -> list[dict[str, str]]:
    """
    Process all blobs in the source container and store structured
    JSON results back under PROCESSED_PREFIX.

    Returns a list of {"source": blob_name, "output": output_blob_name} dicts.
    """
    blob_service = _make_blob_client()
    container_client = blob_service.get_container_client(CONTAINER_NAME)

    source_blobs = list_source_blobs(container_client, prefix=source_prefix)
    logger.info("Found %d source blob(s) to process.", len(source_blobs))

    results = []
    for blob_name in source_blobs:
        logger.info("── Processing: %s", blob_name)
        try:
            blob_bytes = download_blob_bytes(container_client, blob_name)
            structured_json = analyse_blob_with_document_intelligence(
                blob_name,
                blob_bytes,
                model_id,
            )
            output_blob = upload_json_result(
                container_client, blob_name, structured_json
            )
            results.append({"source": blob_name, "output": output_blob, "status": "ok"})
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to process %s: %s", blob_name, exc)
            results.append(
                {"source": blob_name, "output": "", "status": f"error: {exc}"}
            )

    return results


# ------------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    summary = run_pipeline()
    print("\n=== Pipeline summary ===")
    for item in summary:
        status_icon = "✓" if item["status"] == "ok" else "✗"
        print(
            f"  {status_icon} {item['source']}  →  {item.get('output', '')}  [{item['status']}]"
        )


if __name__ == "__main__":
    main()
