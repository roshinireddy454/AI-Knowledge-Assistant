from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import Settings


def get_embedding_function(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Return the embedding model.

    This is the ONLY place that knows we use Google Gemini for embeddings.
    Everything else in the app calls `.embed_documents(...)` / `.embed_query(...)`
    on whatever this returns — swapping to a different provider (e.g. a local
    sentence-transformers model) later means changing only this function.
    """
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
