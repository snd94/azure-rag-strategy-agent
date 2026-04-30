"""Client for interacting with an existing Foundry agent using Microsoft Agent Framework.

Environment variables:
- FOUNDRY_PROJECT_ENDPOINT (or AZURE_AI_PROJECT_ENDPOINT)
- FOUNDRY_MODEL_DEPLOYMENT_NAME (or AZURE_AI_MODEL_DEPLOYMENT_NAME)
- FOUNDRY_AGENT_NAME (optional, defaults to "mcc-strategy")

Run:
        python strategy_agent.py
"""

from __future__ import annotations

import asyncio
import os

from agent_framework.foundry import FoundryAgent
from azure.identity.aio import AzureCliCredential
from dotenv import load_dotenv

load_dotenv(override=False)


def _get_required_env(primary: str, fallback: str | None = None) -> str:
    value = (os.getenv(primary) or "").strip()
    if not value and fallback:
        value = (os.getenv(fallback) or "").strip()
    if not value:
        if fallback:
            raise ValueError(
                f"Missing required environment variable: {primary} (or {fallback})"
            )
        raise ValueError(f"Missing required environment variable: {primary}")
    return value


def _as_text(value: object) -> str:
    if value is None:
        return ""
    text = getattr(value, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    return str(value)


async def run_chat() -> None:
    project_endpoint = _get_required_env(
        "FOUNDRY_PROJECT_ENDPOINT", "AZURE_AI_PROJECT_ENDPOINT"
    )
    agent_name = (os.getenv("FOUNDRY_AGENT_NAME") or "mcc-strategy").strip()

    credential = AzureCliCredential()

    async with credential:
        agent = FoundryAgent(
            project_endpoint=project_endpoint,
            agent_name=agent_name,
            credential=credential,
            instructions=(
                "You are mcc-strategy. Answer with content grounded in the configured Foundry resources. "
                "If information is missing, clearly say you do not know."
            ),
        )
        session = agent.create_session()

        print(f"Connected to Foundry agent: {agent_name}")
        print("Type 'exit' to quit.")

        while True:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Ending chat.")
                return

            try:
                stream = agent.run(user_input, stream=True, session=session)
                print("Agent: ", end="", flush=True)
                async for chunk in stream:
                    chunk_text = getattr(chunk, "text", None)
                    if chunk_text:
                        print(chunk_text, end="", flush=True)
                final = await stream.get_final_response()
                if not getattr(final, "text", None):
                    print(_as_text(final), end="", flush=True)
                print("\n")
            except Exception as exc:
                print(f"Error while calling Foundry agent: {exc}")


def main() -> None:
    asyncio.run(run_chat())


if __name__ == "__main__":
    main()
