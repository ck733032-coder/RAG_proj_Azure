from dotenv import load_dotenv
import os

from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile
)

load_dotenv()


def create_index(
    endpoint: str,
    index_name: str,
    embedding_dimensions: int = 1536
) -> None:
    """
    Create Azure AI Search index (RBAC), deleting existing index first.

    Args:
        endpoint: Azure AI Search endpoint.
        index_name: Index name.
        embedding_dimensions: Embedding dimensions.
    """
    client = SearchIndexClient(
        endpoint=endpoint,
        credential=DefaultAzureCredential()
    )

    # Delete existing index (if present) so schema is recreated cleanly
    try:
        client.delete_index(index_name)
        print(f"Deleted existing index '{index_name}'.")
    except ResourceNotFoundError:
        print(f"Index '{index_name}' not found. Creating new one.")

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="company", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="year", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="source_file", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="content", type=SearchFieldDataType.String, searchable=True),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name="vector-profile"
        )
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(name="hnsw-config")
        ],
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config"
            )
        ]
    )

    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search
    )

    client.create_index(index)
    print(f"Index '{index_name}' created successfully.")


if __name__ == "__main__":
    create_index(
        endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
    )