import uuid
from types import SimpleNamespace
from azure.search.documents import SearchClient
from azure.core.credentials import TokenCredential
from azure.identity import DefaultAzureCredential


class AzureAISearchVectorStore:
    """Azure AI Search vector store (RBAC/AAD-based)."""

    def __init__(
        self,
        endpoint: str,
        index_name: str,
        credential: TokenCredential | None = None
    ) -> None:
        self.client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=credential or DefaultAzureCredential()
        )

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str
    ) -> None:
        """Upload chunks to Azure AI Search."""
        documents = []

        for chunk in chunks:
            vector = embeddings.embed_query(chunk.page_content)

            documents.append(
                {
                    "id": str(uuid.uuid4()),
                    "company": company,
                    "year": year,  # keep type aligned with your index schema
                    "source_file": source_file,
                    "content": chunk.page_content,
                    "content_vector": vector
                }
            )

        result = self.client.upload_documents(documents=documents)
        uploaded = sum(item.succeeded for item in result)
        print(f"Uploaded {uploaded}/{len(documents)} chunks.")


class Retriever:
    """Simple wrapper around Azure Search client for retrieving relevant chunks."""

    def __init__(self, client):
        self.client = client

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20
    ) -> list:
        filter_expr = None
        if company and year:
            # If your index field "year" is Edm.String, keep quotes around year.
            # If it's Edm.Int32, remove quotes.
            filter_expr = f"company eq '{company}' and year eq '{year}'"

        results = self.client.search(
            search_text=query,
            top=top_k,
            filter=filter_expr
        ) if filter_expr else self.client.search(
            search_text=query,
            top=top_k
        )

        documents = []
        for result in results:
            content = result.get("content", "")
            documents.append(SimpleNamespace(page_content=content))
        return documents