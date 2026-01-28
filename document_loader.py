"""
Document loader module for the RAG pipeline.
Supports loading documents from various file formats.
"""

import os
from pathlib import Path
from typing import List
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader,
    UnstructuredMarkdownLoader
)
from langchain_core.documents import Document
from utils import get_logger, validate_file_path, validate_directory_path

logger = get_logger(__name__)

class DocumentLoader:
    """Load documents from various file formats."""
    
    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.docx': Docx2txtLoader,
        '.csv': CSVLoader,
        '.md': TextLoader,  # Use TextLoader for markdown to avoid connection issues
    }
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a single document.
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of Document objects
        """
        try:
            path = validate_file_path(file_path)
            extension = path.suffix.lower()
            
            if extension not in self.SUPPORTED_EXTENSIONS:
                logger.warning(f"Unsupported file type: {extension}")
                return []
            
            loader_class = self.SUPPORTED_EXTENSIONS[extension]
            loader = loader_class(str(path))
            documents = loader.load()
            
            logger.info(f"Loaded {len(documents)} document(s) from {path.name}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            return []
    
    def load_documents(self, directory_path: str) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of all loaded Document objects
        """
        try:
            dir_path = validate_directory_path(directory_path)
            all_documents = []
            
            for file_path in dir_path.rglob('*'):
                if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    documents = self.load_document(str(file_path))
                    all_documents.extend(documents)
            
            logger.info(f"Loaded total of {len(all_documents)} document(s) from {directory_path}")
            return all_documents
            
        except Exception as e:
            logger.error(f"Error loading documents from directory {directory_path}: {e}")
            return []
    
    def load_from_paths(self, file_paths: List[str]) -> List[Document]:
        """
        Load documents from a list of file paths.
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of all loaded Document objects
        """
        all_documents = []
        for file_path in file_paths:
            documents = self.load_document(file_path)
            all_documents.extend(documents)
        
        logger.info(f"Loaded total of {len(all_documents)} document(s) from {len(file_paths)} file(s)")
        return all_documents
