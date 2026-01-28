"""
Utility functions for the RAG pipeline.
"""

import os
import time
import logging
from functools import wraps
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def get_logger(name):
    """Get a logger instance."""
    return logging.getLogger(name)

def validate_file_path(file_path):
    """
    Validate that a file path exists and is a file.
    
    Args:
        file_path: Path to validate
        
    Returns:
        Path object if valid
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If path is not a file
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    return path

def validate_directory_path(dir_path):
    """
    Validate that a directory path exists and is a directory.
    
    Args:
        dir_path: Path to validate
        
    Returns:
        Path object if valid
        
    Raises:
        FileNotFoundError: If directory doesn't exist
        ValueError: If path is not a directory
    """
    path = Path(dir_path)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    if not path.is_dir():
        raise ValueError(f"Path is not a directory: {dir_path}")
    return path

def ensure_directory(dir_path):
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        dir_path: Path to directory
        
    Returns:
        Path object
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def timing_decorator(func):
    """
    Decorator to measure function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Wrapped function
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger = get_logger(func.__module__)
        logger.info(f"{func.__name__} took {end_time - start_time:.2f} seconds")
        return result
    return wrapper

def count_tokens(text, model="gpt-3.5-turbo"):
    """
    Count the number of tokens in a text string.
    
    Args:
        text: Text to count tokens for
        model: Model name for tokenizer
        
    Returns:
        Number of tokens
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception as e:
        # Fallback to rough estimation if tiktoken fails
        logger = get_logger(__name__)
        logger.warning(f"Token counting failed: {e}. Using rough estimation.")
        return len(text) // 4  # Rough estimation: ~4 chars per token

def format_sources(documents):
    """
    Format source documents for display.
    
    Args:
        documents: List of Document objects
        
    Returns:
        Formatted string with source information
    """
    if not documents:
        return "No sources found."
    
    sources = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', 'N/A')
        sources.append(f"{i}. {source} (Page: {page})")
    
    return "\n".join(sources)
