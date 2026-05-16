# 📄 RAG PDF Chatbot

A full-stack AI-powered PDF chatbot built with **FastAPI**, **Streamlit**, **Google Gemini**, and **FAISS** vector search. Upload any PDF and ask questions — get accurate answers instantly.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![Gemini](https://img.shields.io/badge/Google-Gemini%202.5%20Flash-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-purple)

---

## 🚀 Features

- 📤 Upload single or multiple PDF files
- 🔍 Semantic search using FAISS vector store
- 🤖 AI answers powered by Google Gemini 2.5 Flash
- 💬 Chat history with beautiful Streamlit UI
- ⚡ REST API with FastAPI + Swagger docs
- 🧠 HuggingFace embeddings (`all-MiniLM-L6-v2`)

---

## 🏗️ Project Structure

```
RAG-PDF-CHATBOT/
├── .streamlit/
│   └── config.toml        # Streamlit config (disables noisy watcher)
├── faiss_index/           # Auto-generated vector store
├── uploads/               # Uploaded PDF storage
├── .env                   # API keys (never commit this!)
├── app.py                 # FastAPI backend
├── rag_pipeline.py        # Shared RAG logic
├── requirements.txt       # Python dependencies
└── streamlit_app.py       # Streamlit frontend
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/rag-pdf-chatbot.git
cd rag-pdf-chatbot
```

### 2. Create virtual environment
```bash
python -m venv myenv

# Windows
myenv\Scripts\activate

# Mac/Linux
source myenv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
HF_TOKEN=your_huggingface_token_here
```

- **Google Gemini API Key** → https://aistudio.google.com/app/apikey (free)
- **HuggingFace Token** → https://huggingface.co/settings/tokens (free, Read type)

---

## ▶️ Running the App

### Streamlit UI (recommended)
```bash
streamlit run streamlit_app.py
```
Open → http://localhost:8501

### FastAPI Backend (optional)
```bash
uvicorn app:app --reload --port 8000
```
Swagger docs → http://localhost:8000/docs

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/upload-pdf/` | Upload & process PDF(s) |
| `POST` | `/ask/` | Ask a question |
| `DELETE` | `/clear/` | Clear all data |

### Example: Upload PDF
```bash
curl -X POST "http://localhost:8000/upload-pdf/" \
  -F "files=@document.pdf"
```

### Example: Ask Question
```bash
curl -X POST "http://localhost:8000/ask/" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

---

## 🧠 How It Works

```
PDF Upload
    │
    ▼
Extract Text (PyPDF2)
    │
    ▼
Split into Chunks (LangChain RecursiveTextSplitter)
    │
    ▼
Generate Embeddings (HuggingFace all-MiniLM-L6-v2)
    │
    ▼
Store in FAISS Vector DB
    │
    ▼
User Question → Similarity Search → Top 3 Chunks
    │
    ▼
Google Gemini 2.5 Flash → Answer
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Backend | FastAPI |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | FAISS (CPU) |
| PDF Parsing | PyPDF2 |
| Framework | LangChain |

---

## 📦 Requirements

```
fastapi
uvicorn[standard]
streamlit
python-dotenv
PyPDF2
langchain
langchain-text-splitters
langchain-community
langchain-google-genai
langchain-huggingface
faiss-cpu
sentence-transformers
python-multipart
torchvision
```

---

## 🔒 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | ✅ Yes | Google Gemini API key |
| `HF_TOKEN` | ⚡ Optional | HuggingFace token (removes rate limit warning) |

---

## 📝 License

MIT License — feel free to use and modify.

---

## 🙌 Acknowledgements

- [LangChain](https://github.com/langchain-ai/langchain)
- [Google Gemini](https://aistudio.google.com)
- [FAISS by Meta](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io)
- [HuggingFace](https://huggingface.co)
