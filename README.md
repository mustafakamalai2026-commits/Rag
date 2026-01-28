# 🤖 AI-Document-Intelligence
### *A powerful RAG-based search system to chat with your documents.*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Project-green.svg)](https://langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--3.5-orange.svg)](https://openai.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

**AI-Document-Intelligence** is a production-ready Retrieval-Augmented Generation (RAG) pipeline that allows you to chat with your data. Whether it's complex PDFs, meeting notes, or technical manuals, this tool indexes your documents and provides accurate answers with transparent **source citations**.

---

## 🌟 Key Features

- 📄 **Multi-Format Support**: Query PDFs, DOCX, TXT, CSV, and Markdown files.
- ⚡ **Lightning Fast Search**: Powered by **FAISS** index for semantic similarity search.
- 🧠 **Context-Aware Answers**: Uses **LangChain LCEL** to orchestrate high-quality responses via OpenAI GPT models.
- 🌐 **Web & CLI Interfaces**: 
  - A modern **Streamlit** dashboard for drag-and-drop uploads.
  - Interactive **CLI** for developers.
- 📚 **Source Verification**: Every answer comes with exact page numbers and file references (View Sources).
- 💾 **Vector Persistence**: Your "Brain" is saved locally, so you don't have to re-index every time.
- 🛠️ **SSL Error Handling**: Automatically configured to bypass common Windows certificate issues.

---

## 🚀 Getting Started

### 1. Requirements
- Python 3.9+
- OpenAI API Key

### 2. Installation
Clone this repository and install the dependencies:

```bash
git clone https://github.com/yourusername/AI-Document-Intelligence.git
cd AI-Document-Intelligence
pip install -r requirements.txt
```

### 3. Configuration
Rename `.env.example` to `.env` and add your OpenAI key:

```env
OPENAI_API_KEY=sk-your-key-here
CHUNK_SIZE=1000
TOP_K_RESULTS=4
```

---

## 🎮 How to Run

### Option A: Modern Web App (Recommended) 🌐
The best way to use the project. Supports file uploads through the browser.
```bash
streamlit run app.py
```

### Option B: Interactive Terminal 💻
Chat directly in your command prompt.
```bash
python example_usage.py
```

### Option C: Automated Demo ⚡
Run a quick end-to-end test with sample data.
```bash
python demo_complete.py
```

---

## 📂 Project Architecture

```
├── app.py              # Modern Streamlit Web UI
├── rag_pipeline.py     # Main Logic & LCEL Chain
├── vector_store.py     # FAISS Index Management
├── document_loader.py  # PDF, DOCX, TXT Loader
├── embeddings.py       # OpenAI Embedding Logic
├── config.py           # Settings & Environment
├── data/               # Drop your documents here
└── faiss_index/        # Local Vector Storage
```

---

## 🎓 How It Works

1. **Ingestion**: Documents are loaded and broken into small, semantic chunks.
2. **Embedding**: Each chunk is converted into a mathematical vector using `text-embedding-ada-002`.
3. **Storage**: Vectors are indexed in a local directory for instant lookup.
4. **Retrieval**: When you ask a question, the top 4 most relevant chunks are fetched.
5. **Generation**: GPT-3.5-Turbo synthesizes the retrieved chunks into a natural answer.

---

## 🔐 Security & Best Practices

- This project includes **SSL certificate bypass** logic for local stability on Windows.
- **NEVER** upload your `.env` file to GitHub (it is ignored by `.gitignore`).
- For production, replace FAISS with a cloud vector store like **Pinecone** or **MongoDB Atlas**.

---

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License
Open source under the [MIT License](LICENSE).

---
**Made with ❤️ using LangChain and OpenAI**
