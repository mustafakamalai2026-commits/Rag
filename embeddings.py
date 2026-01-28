"""
Embeddings module for the RAG pipeline.
Handles creation of vector embeddings from text.
"""

import httpx
from langchain_openai import OpenAIEmbeddings
from config import Config
from utils import get_logger

logger = get_logger(__name__)

def create_embeddings(model: str = None) -> OpenAIEmbeddings:
    """
    Create an embeddings instance.
    
    Args:
        model: Embedding model name (uses config default if None)
        
    Returns:
        OpenAIEmbeddings instance
    """
    model = model or Config.EMBEDDING_MODEL
    
    # Create HTTP clients that bypass SSL verification
    http_client = httpx.Client(verify=False)
    async_client = httpx.AsyncClient(verify=False)
    
    embeddings = OpenAIEmbeddings(
        model=model,
        openai_api_key=Config.OPENAI_API_KEY,
        http_client=http_client,
        async_client=async_client
    )
    
    logger.info(f"Created embeddings with model: {model}")
    return embeddings
