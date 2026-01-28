import streamlit as st
import os
import warnings
from rag_pipeline import RAGPipeline
from utils import format_sources

# Suppress SSL warnings (as we did in the fixed modules)
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="LangChain RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state for RAG pipeline
if 'rag' not in st.session_state:
    with st.spinner("Initializing AI Brain..."):
        try:
            rag = RAGPipeline(verbose=False)
            st.session_state.rag = rag
        except Exception as e:
            st.error(f"Error initializing RAG: {e}")

# Sidebar for configuration and ingestion
with st.sidebar:
    st.title("⚙️ Control Panel")
    st.markdown("---")
    
    st.subheader("📚 Knowledge Base")
    data_dir = "data"
    
    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload documents", 
        accept_multiple_files=True,
        type=['pdf', 'txt', 'docx', 'csv', 'md']
    )
    
    if uploaded_files:
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        for uploaded_file in uploaded_files:
            file_path = os.path.join(data_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} files to '{data_dir}'")

    if st.button("🚀 Index Documents", use_container_width=True):
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            st.warning(f"Created '{data_dir}' folder. Add files there!")
        else:
            with st.spinner("Ingesting documents..."):
                try:
                    st.session_state.rag.ingest_documents(data_dir, is_directory=True)
                    st.success(f"Indexed files from '{data_dir}'")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    st.markdown("---")
    st.subheader("Status")
    if 'rag' in st.session_state and st.session_state.rag.retriever:
        st.success("✅ Brain Ready")
    else:
        st.info("💡 Load documents to start")

# Main UI
st.title("🤖 LangChain RAG Search Assistant")
st.markdown("""
Ask questions about your documents! This system uses **Retrieval-Augmented Generation** 
to provide accurate answers with source citations.
""")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("📚 View Sources"):
                st.info(message["sources"])

# User input
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        if 'rag' in st.session_state and st.session_state.rag.retriever:
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.rag.query(prompt)
                    response = result['answer']
                    sources = result.get('sources', "No specific sources found.")
                    
                    st.markdown(response)
                    with st.expander("📚 View Sources"):
                        st.info(sources)
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response,
                        "sources": sources
                    })
                except Exception as e:
                    st.error(f"An error occurred: {e}")
        else:
            st.warning("⚠️ Please click 'Load/Refresh Documents' in the sidebar first!")

# Footer
st.markdown("---")
st.caption("Powered by LangChain, FAISS, and OpenAI. SSL verification is disabled for local environment stability.")
