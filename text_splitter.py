"""
Text splitter module for the RAG pipeline.
Handles chunking of documents for efficient processing.
"""

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import Config
from utils import get_logger

logger = get_logger(__name__)

def create_text_splitter(
    chunk_size: int = None,
    chunk_overlap: int = None
) -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter with configured parameters.
    
    Args:
        chunk_size: Size of each text chunk (uses config default if None)
        chunk_overlap: Overlap between chunks (uses config default if None)
        
    Returns:
        RecursiveCharacterTextSplitter instance
    """
    chunk_size = chunk_size or Config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    logger.info(f"Created text splitter with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
    return splitter

def split_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[Document]:
    """
    Split documents into smaller chunks.
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each text chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of split document chunks
    """
    if not documents:
        logger.warning("No documents provided for splitting")
        return []
    
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    split_docs = splitter.split_documents(documents)
    
    logger.info(f"Split {len(documents)} document(s) into {len(split_docs)} chunks")
    return split_docs
