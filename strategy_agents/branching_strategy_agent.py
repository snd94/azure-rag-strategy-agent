"""Foundry agent for branching strategy guidance with AI search tool.

Run this separately:
    python branching_strategy_agent.py

It starts on port 8896 and exposes a POST /strategy endpoint.
"""

from __future__ import annotations

import logging
import os

import requests
import uvicorn
from agent_framework import Agent, Message, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv(override=False)

logger = logging.getLogger(__name__)


@tool(approval_mode="never_require")
def ai_search(query: str, max_results: int = 5) -> dict:
    """Query Azure AI Search index and return concise results.

    Args:
        query: Search query from the user.
        max_results: Maximum number of items to return (1-10).
    """
    max_results = max(1, min(max_results, 10))
    endpoint = (os.getenv("AZURE_AI_SEARCH_ENDPOINT") or "").strip()
    api_key = (os.getenv("AZURE_AI_SEARCH_API_KEY") or "").strip()
    index_name = (
        os.getenv("AZURE_AI_SEARCH_INDEX_NAME") or "rag-1775796582364"
    ).strip()

    if not endpoint:
        raise ValueError(
            "Missing Azure AI Search endpoint. Set AZURE_AI_SEARCH_ENDPOINT."
        )
    if not api_key:
        raise ValueError(
            "Missing Azure AI Search API key. Set AZURE_AI_SEARCH_API_KEY."
        )

    url = f"{endpoint.rstrip('/')}/indexes/{index_name}/docs/search"
    payload = {
        "search": query,
        "top": max_results,
        "queryType": "simple",
    }
    headers = {
        "Content-Type": "application/json",
        "api-key": api_key,
    }

    response = requests.post(
        url,
        params={"api-version": "2024-07-01"},
        json=payload,
        headers=headers,
        timeout=20,
    )
    response.raise_for_status()

    results: list[dict] = []
    for doc in response.json().get("value", []):
        title = doc.get("title") or doc.get("name") or doc.get("id") or "Result"
        snippet = (
            doc.get("content")
            or doc.get("chunk")
            or doc.get("text")
            or doc.get("summary")
            or str(doc)
        )
        source = doc.get("source") or doc.get("url") or "azure-ai-search"
        results.append(
            {
                "title": str(title),
                "snippet": str(snippet)[:1200],
                "source": str(source),
                "score": doc.get("@search.score"),
            }
        )

    return {
        "query": query,
        "index": index_name,
        "results": results[:max_results],
        "result_count": len(results[:max_results]),
    }


def create_branching_strategy_agent() -> Agent:
    """Create the Foundry agent named exactly as requested by the user."""
    required_vars = ["AZURE_AI_PROJECT_ENDPOINT", "AZURE_AI_MODEL_DEPLOYMENT_NAME"]
    for key in required_vars:
        if not os.environ.get(key):
            raise ValueError(f"Missing required environment variable: {key}")

    client = FoundryChatClient(
        project_endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        credential=AzureCliCredential(),
    )

    return Agent(
        id="branching_strategy_agent",
        name="branching strategy_agent",
        instructions=(
            "You are a branching strategy expert. "
            "Answer questions about branching strategies in software development, such as Git Flow, Trunk Based Development, and others. "
            "Provide guidance on best practices, pros and cons of different strategies, and recommendations based on project needs. "
            "Use the AI search tool to find up-to-date information from the web when needed. "
            "Be concise and informative in your responses. "
            "Its used to query PPT file for the branching strategy document. Please feel free to say don't know if the content is not related to the strategy present in the document."
            "Do not use external knowledge. Answer only from provided sources."
        ),
        client=client,
        tools=[ai_search],
    )


class ChatRequest(BaseModel):
    message: str


def create_app() -> FastAPI:
    app = FastAPI(title="Branching Strategy Agent")

    cors_origins = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:5173").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    agent = create_branching_strategy_agent()

    @app.post("/strategy")
    async def strategy(request: ChatRequest) -> dict:
        messages = [Message(role="user", contents=request.message)]
        response = await agent.run(messages)
        return {"reply": response.text or "No response."}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    host = os.getenv("BRANCHING_STRATEGY_HOST", "127.0.0.1")
    port = int(os.getenv("BRANCHING_STRATEGY_PORT", "8896"))
    print(f"Branching strategy agent running at http://{host}:{port}")
    print('Endpoint: POST /strategy  Body: {"message": "..."}')
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
