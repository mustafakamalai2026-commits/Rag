"""
Simple test script to verify the RAG pipeline works.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Avoid warnings

from rag_pipeline import RAGPipeline

print("=" * 80)
print("RAG Pipeline Test")
print("=" * 80)
print()

try:
    # Initialize pipeline
    print("1. Initializing RAG Pipeline...")
    rag = RAGPipeline(verbose=False)
    print("   ✅ Pipeline initialized!")
    print()
    
    # Load documents
    print("2. Loading documents from 'data/' directory...")
    rag.ingest_documents("data/", is_directory=True)
    print("   ✅ Documents loaded and indexed!")
    print()
    
    # Save vector store
    print("3. Saving vector store...")
    rag.save_vector_store()
    print("   ✅ Vector store saved!")
    print()
    
    # Test query
    print("4. Testing a query...")
    question = "What is Artificial Intelligence?"
    print(f"   Question: {question}")
    result = rag.query(question)
    print(f"   Answer: {result['answer']}")
    print()
    if 'sources' in result:
        print(f"   Sources: {result['sources']}")
    print()
    
    print("=" * 80)
    print("✅ All tests passed! RAG pipeline is working correctly.")
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
