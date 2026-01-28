"""
Example usage of the RAG pipeline.
Demonstrates how to load documents, create a vector store, and query the system.
"""

from rag_pipeline import RAGPipeline
from utils import get_logger
import os

logger = get_logger(__name__)

def main():
    """Main function demonstrating RAG pipeline usage."""
    
    print("=" * 80)
    print("RAG Pipeline Demo - Question Answering System")
    print("=" * 80)
    print()
    
    # Initialize the RAG pipeline
    print("🚀 Initializing RAG Pipeline...")
    rag = RAGPipeline(verbose=False)
    print("✅ Pipeline initialized successfully!")
    print()
    
    # Check if data directory exists
    data_dir = "data"
    if not os.path.exists(data_dir):
        print(f"❌ Error: '{data_dir}' directory not found!")
        print("Please create a 'data' directory and add some documents to it.")
        return
    
    # Ingest documents
    print(f"📚 Loading documents from '{data_dir}' directory...")
    try:
        rag.ingest_documents(data_dir, is_directory=True)
        print("✅ Documents loaded and indexed successfully!")
        print()
    except Exception as e:
        print(f"❌ Error loading documents: {e}")
        return
    
    # Save the vector store for future use
    print("💾 Saving vector store...")
    rag.save_vector_store()
    print("✅ Vector store saved!")
    print()
    
    # Example queries
    queries = [
        "What is Artificial Intelligence?",
        "What are the types of machine learning?",
        "What are the key features of Python?",
        "What is overfitting in machine learning?",
        "What are some applications of AI?"
    ]
    
    print("=" * 80)
    print("Running Example Queries")
    print("=" * 80)
    print()
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'=' * 80}")
        print(f"Query {i}: {query}")
        print("=" * 80)
        
        try:
            # Get answer
            result = rag.query(query)
            
            # Display answer
            print(f"\n📝 Answer:")
            print(f"{result['answer']}")
            
            # Display sources
            if 'sources' in result:
                print(f"\n📚 Sources:")
                print(result['sources'])
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
    
    print("\n" + "=" * 80)
    print("Demo completed!")
    print("=" * 80)
    print()
    
    # Interactive mode
    print("\n" + "=" * 80)
    print("Interactive Mode - Ask your own questions!")
    print("=" * 80)
    print("Type 'quit' or 'exit' to end the session.")
    print()
    
    while True:
        try:
            user_query = input("\n❓ Your question: ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using the RAG Pipeline! Goodbye!")
                break
            
            if not user_query:
                print("Please enter a question.")
                continue
            
            # Get answer
            result = rag.query(user_query)
            
            # Display answer
            print(f"\n📝 Answer:")
            print(f"{result['answer']}")
            
            # Display sources
            if 'sources' in result:
                print(f"\n📚 Sources:")
                print(result['sources'])
            
        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
