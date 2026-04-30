import os

from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv
from azure.search.documents.indexes import SearchIndexClient, SearchIndexerClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    SearchIndexerDataSourceConnection,
    SearchIndexerDataContainer,
    SearchIndexer,
    SearchIndexerSkillset,
    SplitSkill,
    AzureOpenAIEmbeddingSkill,
    InputFieldMappingEntry,
    OutputFieldMappingEntry,
    SemanticSearch,
    SemanticConfiguration,
    SemanticPrioritizedFields,
    SemanticField,
)

# -----------------------------
# CONFIG (loaded from environment / .env)
# -----------------------------
load_dotenv()


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


search_endpoint = _require_env("AZURE_AI_SEARCH_ENDPOINT_DI")
search_key = _require_env("AZURE_AI_SEARCH_API_KEY_DI")

openai_endpoint = _require_env("AZURE_OPENAI_ENDPOINT")
openai_key = _require_env("AZURE_OPENAI_API_KEY")
embedding_deployment = os.getenv(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"
)

storage_conn_string = _require_env("AZURE_STORAGE_CONNECTION_STRING")
container_name = os.getenv("AZURE_STORAGE_CONTAINER_NAME", "documents")


def main() -> None:
    # -----------------------------
    # CLIENTS
    # -----------------------------
    index_client = SearchIndexClient(search_endpoint, AzureKeyCredential(search_key))
    indexer_client = SearchIndexerClient(
        search_endpoint, AzureKeyCredential(search_key)
    )

    # -----------------------------
    # 1. DATA SOURCE
    # -----------------------------
    data_source = SearchIndexerDataSourceConnection(
        name="blob-datasource",
        type="azureblob",
        connection_string=storage_conn_string,
        container=SearchIndexerDataContainer(name=container_name),
    )
    indexer_client.create_or_update_data_source_connection(data_source)

    # -----------------------------
    # 2. INDEX (VECTOR + SEMANTIC)
    # -----------------------------
    index = SearchIndex(
        name="rag-index",
        fields=[
            SimpleField(name="id", type="Edm.String", key=True),
            SearchableField(name="content", type="Edm.String"),
            SimpleField(name="chunk", type="Edm.String"),
            SearchField(
                name="embedding",
                type="Collection(Edm.Single)",
                searchable=True,
                hidden=True,
                vector_search_dimensions=3072,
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
                        resource_url=openai_endpoint,
                        api_key=openai_key,
                        deployment_name=embedding_deployment,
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

    index_client.create_or_update_index(index)

    # -----------------------------
    # 3. SKILLSET (CHUNK + EMBED)
    # -----------------------------
    skillset = SearchIndexerSkillset(
        name="rag-skillset",
        skills=[
            SplitSkill(
                name="split-skill",
                text_split_mode="pages",
                maximum_page_length=2000,
                inputs=[
                    InputFieldMappingEntry(name="text", source="/document/content")
                ],
                outputs=[
                    OutputFieldMappingEntry(name="textItems", target_name="chunks")
                ],
            ),
            AzureOpenAIEmbeddingSkill(
                name="embedding-skill",
                resource_url=openai_endpoint,
                api_key=openai_key,
                deployment_name=embedding_deployment,
                model_name="text-embedding-3-large",
                dimensions=3072,
                inputs=[
                    InputFieldMappingEntry(name="text", source="/document/chunks/*")
                ],
                outputs=[
                    OutputFieldMappingEntry(name="embedding", target_name="embedding")
                ],
            ),
        ],
    )

    indexer_client.create_or_update_skillset(skillset)

    # -----------------------------
    # 4. INDEXER
    # -----------------------------
    indexer = SearchIndexer(
        name="rag-indexer",
        data_source_name="blob-datasource",
        target_index_name="rag-index",
        skillset_name="rag-skillset",
    )

    indexer_client.create_or_update_indexer(indexer)

    print("RAG pipeline created successfully!")


if __name__ == "__main__":
    main()
