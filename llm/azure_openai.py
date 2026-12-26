import os
import re
import openai

from dotenv import load_dotenv
from pydantic import BaseModel
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

load_dotenv()

# Prevent accidental API-key fallback
os.environ.pop("AZURE_OPENAI_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)


def get_openai_client() -> AzureOpenAI:
    """
    Create Azure OpenAI client using RBAC (Azure AD token), not API key.
    """
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

    if not endpoint:
        raise RuntimeError("Missing AZURE_OPENAI_ENDPOINT in .env")

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default"
    )

    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_version=api_version,
        azure_ad_token_provider=token_provider
    )


def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None
) -> BaseModel:
    """
    Generate structured output from Azure OpenAI using RBAC auth.
    """
    model = model or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
    if not model:
        raise RuntimeError("Missing AZURE_OPENAI_CHAT_DEPLOYMENT in .env")

    client = get_openai_client()

    messages = [
        {"role": "system", "content": "You are an expert financial analyst."},
        {"role": "user", "content": prompt},
    ]

    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=messages,
            response_format=response_model
        )
        return response.choices[0].message.parsed

    except openai.BadRequestError as exc:
        # Fallback if structured outputs aren't supported by deployment/model
        msg = str(exc)
        if "response_format" in msg or "json_schema" in msg or "Structured Outputs" in msg:
            fallback = client.chat.completions.create(
                model=model,
                messages=messages
            )

            text = fallback.choices[0].message.content or ""
            match = re.search(r"\{.*\}", text, re.S)
            json_text = match.group(0) if match else text

            try:
                if isinstance(json_text, str) and json_text.strip() in ("null", "None", ""):
                    if hasattr(response_model, "model_construct"):
                        return response_model.model_construct()
                    if hasattr(response_model, "model_validate"):
                        return response_model.model_validate({})
                    return response_model.parse_obj({})  # pydantic v1 fallback

                if hasattr(response_model, "model_validate_json"):  # pydantic v2
                    return response_model.model_validate_json(json_text)
                return response_model.parse_raw(json_text)  # pydantic v1

            except Exception as e:
                raise RuntimeError(
                    f"Failed to parse JSON fallback response: {e}\nRaw output:\n{text}"
                ) from e

        raise