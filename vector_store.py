"""
Vector store module for the RAG pipeline.
Handles storage and retrieval of document embeddings using FAISS.
"""

import os
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from embeddings import create_embeddings
from config import Config
from utils import get_logger, ensure_directory

logger = get_logger(__name__)

class VectorStore:
    """Manage FAISS vector store for document embeddings."""
    
    def __init__(self, embeddings=None):
        """
        Initialize vector store.
        
        Args:
            embeddings: Embeddings instance (creates default if None)
        """
        self.embeddings = embeddings or create_embeddings()
        self.vector_store = None
    
    def create_from_documents(self, documents: List[Document]) -> FAISS:
        """
        Create a new vector store from documents.
        
        Args:
            documents: List of documents to index
            
        Returns:
            FAISS vector store
        """
        if not documents:
            raise ValueError("Cannot create vector store from empty document list")
        
        logger.info(f"Creating vector store from {len(documents)} documents")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        logger.info("Vector store created successfully")
        
        return self.vector_store
    
    def add_documents(self, documents: List[Document]):
        """
        Add documents to existing vector store.
        
        Args:
            documents: List of documents to add
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Use create_from_documents first.")
        
        if not documents:
            logger.warning("No documents provided to add")
            return
        
        logger.info(f"Adding {len(documents)} documents to vector store")
        self.vector_store.add_documents(documents)
        logger.info("Documents added successfully")
    
    def similarity_search(
        self,
        query: str,
        k: int = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of similar documents
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        k = k or Config.TOP_K_RESULTS
        logger.info(f"Searching for top {k} similar documents")
        
        results = self.vector_store.similarity_search(query, k=k)
        logger.info(f"Found {len(results)} similar documents")
        
        return results
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = None
    ) -> List[tuple]:
        """
        Search for similar documents with relevance scores.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        k = k or Config.TOP_K_RESULTS
        logger.info(f"Searching for top {k} similar documents with scores")
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        logger.info(f"Found {len(results)} similar documents")
        
        return results
    
    def save(self, path: str = None):
        """
        Save vector store to disk.
        
        Args:
            path: Directory path to save to (uses config default if None)
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        path = path or Config.VECTOR_STORE_PATH
        ensure_directory(path)
        
        logger.info(f"Saving vector store to {path}")
        self.vector_store.save_local(path)
        logger.info("Vector store saved successfully")
    
    def load(self, path: str = None):
        """
        Load vector store from disk.
        
        Args:
            path: Directory path to load from (uses config default if None)
        """
        path = path or Config.VECTOR_STORE_PATH
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vector store not found at {path}")
        
        logger.info(f"Loading vector store from {path}")
        self.vector_store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info("Vector store loaded successfully")
    
    def get_retriever(self, k: int = None):
        """
        Get a retriever interface for the vector store.
        
        Args:
            k: Number of results to return
            
        Returns:
            Retriever instance
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        k = k or Config.TOP_K_RESULTS
        return self.vector_store.as_retriever(search_kwargs={"k": k})
