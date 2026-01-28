"""
Demo script showing RAG pipeline capabilities without requiring live API calls.
This demonstrates the document loading, chunking, and vector store creation.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from document_loader import DocumentLoader
from text_splitter import split_documents
from utils import get_logger

logger = get_logger(__name__)

def main():
    print("=" * 80)
    print("RAG Pipeline Demo - Document Processing")
    print("=" * 80)
    print()
    
    # Step 1: Load documents
    print("📚 Step 1: Loading Documents")
    print("-" * 80)
    loader = DocumentLoader()
    documents = loader.load_documents("data/")
    
    print(f"\n✅ Loaded {len(documents)} document(s):")
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get('source', 'Unknown')
        content_preview = doc.page_content[:100].replace('\n', ' ')
        print(f"   {i}. {os.path.basename(source)}")
        print(f"      Preview: {content_preview}...")
    print()
    
    # Step 2: Split documents
    print("✂️  Step 2: Splitting Documents into Chunks")
    print("-" * 80)
    chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
    
    print(f"\n✅ Created {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks[:5], 1):  # Show first 5 chunks
        source = chunk.metadata.get('source', 'Unknown')
        content_preview = chunk.page_content[:80].replace('\n', ' ')
        print(f"   {i}. From {os.path.basename(source)}")
        print(f"      Content: {content_preview}...")
    
    if len(chunks) > 5:
        print(f"   ... and {len(chunks) - 5} more chunks")
    print()
    
    # Step 3: Show what would happen next
    print("🔮 Step 3: Next Steps (Requires OpenAI API)")
    print("-" * 80)
    print("""
With a valid OpenAI API key and network connection, the pipeline would:

1. **Generate Embeddings**: Convert each chunk into a vector embedding
   - Uses OpenAI's text-embedding-ada-002 model
   - Each chunk becomes a 1536-dimensional vector

2. **Create Vector Store**: Store embeddings in FAISS index
   - Enables fast similarity search
   - Can be saved and loaded for reuse

3. **Answer Questions**: Use GPT to answer questions based on retrieved context
   - Retrieves top-k most relevant chunks
   - Sends context + question to GPT
   - Returns answer with source citations

Example queries that would work:
   • "What is Artificial Intelligence?"
   • "What are the types of machine learning?"
   • "What are Python's key features?"
   • "Explain overfitting in machine learning"
    """)
    
    print("=" * 80)
    print("✅ Document processing demonstration complete!")
    print("=" * 80)
    print()
    
    print("📝 Summary:")
    print(f"   - Loaded {len(documents)} documents")
    print(f"   - Created {len(chunks)} searchable chunks")
    print(f"   - Ready for embedding and indexing")
    print()
    
    print("💡 To run the full pipeline:")
    print("   1. Ensure you have a valid OpenAI API key in .env")
    print("   2. Check your internet connection")
    print("   3. Run: python example_usage.py")
    print()

if __name__ == "__main__":
    main()
