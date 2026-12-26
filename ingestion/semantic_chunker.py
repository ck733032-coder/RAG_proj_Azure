from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import AzureOpenAIEmbeddings
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

load_dotenv()

# IMPORTANT: remove any key-based auth env vars so SDK cannot fall back to API key
# os.environ.pop("AZURE_OPENAI_API_KEY", None)
# os.environ.pop("OPENAI_API_KEY", None)


def read_markdown(markdown_file: str) -> str:
    """
    Read markdown content.

    Args:
        markdown_file: Markdown file path.

    Returns:
        Markdown content.
    """
    return Path(markdown_file).read_text(encoding="utf-8")


def chunk_markdown(markdown_file: str, embeddings) -> list[Document]:
    """
    Generate semantic chunks from markdown.

    Args:
        markdown_file: Markdown file path.
        embeddings: Azure OpenAI embedding model.

    Returns:
        List of semantic chunks.
    """
    markdown_content = read_markdown(markdown_file)

    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile"
    )

    return splitter.create_documents([markdown_content])


if __name__ == "__main__":
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")  # deployment name in Azure
    api_version = os.getenv("AZURE_OPENAI_API_EMBEDDING_VERSION", "2023-05-15")

    if not endpoint or not deployment:
        raise RuntimeError(
            "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT in .env"
        )

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default"
    )

    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=endpoint,
        azure_deployment=deployment,
        openai_api_version=api_version,
        azure_ad_token_provider=token_provider,
    )

    markdown_file = "../data/markdown/2024_Apple.md"
    chunks = chunk_markdown(markdown_file=markdown_file, embeddings=embeddings)

    print(f"Generated {len(chunks)} chunks\n")
    for i, chunk in enumerate(chunks[:3], start=1):
        print("=" * 80)
        print(f"Chunk {i}")
        print("=" * 80)
        print(chunk.page_content[:1000])
        print()