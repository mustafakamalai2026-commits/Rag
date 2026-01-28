"""
Main RAG pipeline module.
Orchestrates document loading, indexing, and question answering.
"""

from typing import List, Optional
import httpx
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from document_loader import DocumentLoader
from text_splitter import split_documents
from vector_store import VectorStore
from retriever import Retriever
from config import Config
from utils import get_logger, timing_decorator, format_sources

logger = get_logger(__name__)

class RAGPipeline:
    """End-to-end RAG pipeline for question answering."""
    
    # Default prompt template
    DEFAULT_PROMPT_TEMPLATE = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: """
    
    def __init__(
        self,
        model_name: str = None,
        temperature: float = 0.0,
        verbose: bool = True
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            model_name: LLM model name
            temperature: LLM temperature setting
            verbose: Whether to log verbose output
        """
        self.model_name = model_name or Config.OPENAI_MODEL
        self.temperature = temperature
        self.verbose = verbose
        
        # Initialize components
        self.document_loader = DocumentLoader()
        self.vector_store = VectorStore()
        self.retriever = None
        self.rag_chain = None
        
        # Initialize LLM with SSL verification disabled
        # Create HTTP clients that bypass SSL verification
        http_client = httpx.Client(verify=False)
        async_client = httpx.AsyncClient(verify=False)
        
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            openai_api_key=Config.OPENAI_API_KEY,
            http_client=http_client,
            async_client=async_client
        )
        
        logger.info(f"Initialized RAG pipeline with model: {self.model_name}")
    
    @timing_decorator
    def ingest_documents(
        self,
        source: str,
        is_directory: bool = True,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Ingest documents into the pipeline.
        
        Args:
            source: Path to document or directory
            is_directory: Whether source is a directory
            chunk_size: Text chunk size
            chunk_overlap: Chunk overlap size
        """
        logger.info(f"Ingesting documents from: {source}")
        
        # Load documents
        if is_directory:
            documents = self.document_loader.load_documents(source)
        else:
            documents = self.document_loader.load_document(source)
        
        if not documents:
            raise ValueError(f"No documents loaded from {source}")
        
        # Split documents
        split_docs = split_documents(documents, chunk_size, chunk_overlap)
        
        # Create vector store
        self.vector_store.create_from_documents(split_docs)
        
        # Initialize retriever
        self.retriever = Retriever(self.vector_store)
        
        logger.info(f"Successfully ingested {len(documents)} document(s), "
                   f"split into {len(split_docs)} chunks")
    
    def add_documents(
        self,
        source: str,
        is_directory: bool = True,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Add more documents to existing vector store.
        
        Args:
            source: Path to document or directory
            is_directory: Whether source is a directory
            chunk_size: Text chunk size
            chunk_overlap: Chunk overlap size
        """
        if not self.vector_store.vector_store:
            raise ValueError("Vector store not initialized. Use ingest_documents first.")
        
        logger.info(f"Adding documents from: {source}")
        
        # Load documents
        if is_directory:
            documents = self.document_loader.load_documents(source)
        else:
            documents = self.document_loader.load_document(source)
        
        if not documents:
            logger.warning(f"No documents loaded from {source}")
            return
        
        # Split documents
        split_docs = split_documents(documents, chunk_size, chunk_overlap)
        
        # Add to vector store
        self.vector_store.add_documents(split_docs)
        
        logger.info(f"Added {len(documents)} document(s), split into {len(split_docs)} chunks")
    
    def create_rag_chain(self, prompt_template: str = None):
        """
        Create the RAG chain using LCEL.
        
        Args:
            prompt_template: Custom prompt template
        """
        if not self.retriever:
            raise ValueError("Retriever not initialized. Ingest documents first.")
        
        # Create prompt
        template = prompt_template or self.DEFAULT_PROMPT_TEMPLATE
        prompt = ChatPromptTemplate.from_template(template)
        
        # Get retriever
        retriever = self.retriever.get_langchain_retriever()
        
        # Helper function to format documents
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Create RAG chain using LCEL
        self.rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Store retriever for source documents
        self._retriever_for_sources = retriever
        
        logger.info("RAG chain created successfully")
    
    @timing_decorator
    def query(self, question: str, return_sources: bool = True) -> dict:
        """
        Query the RAG pipeline.
        
        Args:
            question: Question to ask
            return_sources: Whether to return source documents
            
        Returns:
            Dictionary with answer and optionally source documents
        """
        if not self.rag_chain:
            self.create_rag_chain()
        
        logger.info(f"Processing query: {question}")
        
        # Get answer
        answer = self.rag_chain.invoke(question)
        
        # Format response
        response = {
            "question": question,
            "answer": answer
        }
        
        # Get source documents if requested
        if return_sources and hasattr(self, '_retriever_for_sources'):
            source_docs = self._retriever_for_sources.invoke(question)
            response["source_documents"] = source_docs
            response["sources"] = format_sources(source_docs)
        
        logger.info("Query processed successfully")
        return response
    
    def save_vector_store(self, path: str = None):
        """
        Save vector store to disk.
        
        Args:
            path: Path to save to
        """
        self.vector_store.save(path)
    
    def load_vector_store(self, path: str = None):
        """
        Load vector store from disk.
        
        Args:
            path: Path to load from
        """
        self.vector_store.load(path)
        self.retriever = Retriever(self.vector_store)
        logger.info("Vector store loaded and retriever initialized")
