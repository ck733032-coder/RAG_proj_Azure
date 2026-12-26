import os
from pathlib import Path

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from langchain_openai import AzureOpenAIEmbeddings

from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown
from vectorstore.azure_ai_search import AzureAISearchVectorStore, Retriever
from rag.kpi_extractor_rag import extract_financial_metrics
from database.save_metrics import save_metrics

load_dotenv()

# Ensure key-based auth is not used accidentally
os.environ.pop("AZURE_OPENAI_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("AZURE_SEARCH_API_KEY", None)


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename."""
    stem = pdf_file.stem
    parts = stem.split("_")

    if parts and parts[0].isdigit():
        year = parts[0]
        company = parts[-1]
    elif len(parts) >= 2:
        company = parts[0]
        year = parts[1]
    else:
        company = stem
        year = ""

    return company, year


def ingest_document(pdf_path: str, embeddings, vector_store) -> None:
    """Ingest a single PDF document."""
    pdf_file = Path(pdf_path)

    company, year = parse_company_year(pdf_file)
    print(f"Ingesting {pdf_file.name} as company={company!r}, year={year!r}")

    converter = PDFToMarkdownConverter()
    markdown_file = converter.convert_pdf(
        pdf_path=pdf_path,
        output_dir="data/markdown"
    )

    chunks = chunk_markdown(
        markdown_file=markdown_file,
        embeddings=embeddings
    )

    print(f"Generated {len(chunks)} chunks for {pdf_file.name}")

    vector_store.upload_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company=company,
        year=year,
        source_file=pdf_file.name
    )

    metrics = extract_financial_metrics(
        retriever=Retriever(vector_store.client),
        company=company,
        year=int(year) if year.isdigit() else None
    )

    if metrics:
        save_metrics(
            company=company,
            year=int(year) if year.isdigit() else None,
            metrics=metrics
        )


def ingest_directory(input_dir: str) -> None:
    """Ingest all PDFs from a directory using RBAC."""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    api_version = os.getenv("AZURE_OPENAI_API_EMBEDDING_VERSION", "2023-05-15")

    search_endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
    search_index_name = os.getenv("AZURE_SEARCH_INDEX_NAME")

    if not endpoint or not deployment:
        raise RuntimeError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT in .env")
    if not search_endpoint or not search_index_name:
        raise RuntimeError("Set AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_INDEX_NAME in .env")

    # RBAC credential (works locally via az login, or managed identity in Azure)
    credential = DefaultAzureCredential()

    # RBAC token provider for Azure OpenAI data plane
    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default"
    )

    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=endpoint,
        azure_deployment=deployment,      # deployment name (not base model id)
        openai_api_version=api_version,
        azure_ad_token_provider=token_provider
    )

    # IMPORTANT:
    # Your AzureAISearchVectorStore class must support AAD credential-based auth.
    # (endpoint, index_name, credential) pattern:
    vector_store = AzureAISearchVectorStore(
        endpoint=search_endpoint,
        index_name=search_index_name,
        credential=credential
    )

    pdf_files = list(Path(input_dir).glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF(s)")

    for pdf_file in pdf_files:
        ingest_document(
            pdf_path=str(pdf_file),
            embeddings=embeddings,
            vector_store=vector_store
        )


if __name__ == "__main__":
    ingest_directory("data/raw_pdfs")