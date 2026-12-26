import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from azure.identity import DefaultAzureCredential

from vectorstore.azure_ai_search import AzureAISearchVectorStore, Retriever
from llm.azure_openai import get_openai_client

router = APIRouter()

class ChatRequest(BaseModel):
    question: str
    company: str | None = None
    year: int | None = None

@router.post("/chat")
async def chat(request: ChatRequest):
    try:
        # Use Entra ID credentials (Managed Identity locally -> Azure CLI/VSCode, in Azure -> MI)
        credential = DefaultAzureCredential()

        # Initialize vector store + retriever with RBAC credential
        vector_store = AzureAISearchVectorStore(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
            credential=credential
        )
        retriever = Retriever(vector_store.client)

        # Retrieve relevant context
        if request.company and request.year:
            docs = retriever.invoke(
                query=request.question,
                company=request.company,
                year=request.year
            )
        else:
            docs = retriever.invoke(query=request.question)

        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = (
            
            "You are an expert financial analyst. Use the following context from corporate reports "
            "to answer the user's question. If the context does not contain relevant information, "
            "politely indicate that you do not have enough data.\n\n"
            f"Context:\n{context}\n\n"
            f"User Question: {request.question}\n\nAnswer:"
        )

        client = get_openai_client()
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
            messages=[{"role": "user", "content": prompt}]
        )

        return {"answer": response.choices[0].message.content}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))