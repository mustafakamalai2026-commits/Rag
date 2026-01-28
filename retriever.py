"""
Retriever module for the RAG pipeline.
Provides advanced retrieval strategies.
"""

from typing import List
from langchain_core.documents import Document
from vector_store import VectorStore
from config import Config
from utils import get_logger

logger = get_logger(__name__)

class Retriever:
    """Advanced retrieval strategies for RAG."""
    
    def __init__(self, vector_store: VectorStore):
        """
        Initialize retriever.
        
        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
    
    def retrieve(
        self,
        query: str,
        k: int = None,
        with_scores: bool = False
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            k: Number of results to return
            with_scores: Whether to return similarity scores
            
        Returns:
            List of relevant documents or (document, score) tuples
        """
        k = k or Config.TOP_K_RESULTS
        
        if with_scores:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            logger.info(f"Retrieved {len(results)} documents with scores")
            return results
        else:
            results = self.vector_store.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(results)} documents")
            return results
    
    def get_langchain_retriever(self, k: int = None):
        """
        Get LangChain retriever interface.
        
        Args:
            k: Number of results to return
            
        Returns:
            LangChain retriever
        """
        return self.vector_store.get_retriever(k=k)
