import os
import shutil
import warnings
warnings.filterwarnings("ignore")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse   # ✅ import at top
from pydantic import BaseModel
from typing import List

from rag_pipeline import (
    get_pdf_text,
    get_text_chunks,
    get_vector_store,
    ask_question,
)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG PDF Chatbot API",
    description="Upload PDFs and ask questions using Gemini + FAISS",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR  = "uploads"
FAISS_INDEX = "faiss_index"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Request model ─────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def home():
    return {"message": "✅ RAG PDF Chatbot API is Running"}


# ✅ Fixes favicon 404 warning in browser/logs
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    favicon_path = "favicon.ico"
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path)
    return JSONResponse(status_code=204, content=None)  # silent 204 if no file


@app.post("/upload-pdf/", tags=["PDF"])
async def upload_pdf(files: List[UploadFile] = File(...)):
    """
    Upload one or multiple PDF files.
    Extracts text → chunks → stores in FAISS vector DB.
    """

    # Validate: PDFs only
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"❌ '{file.filename}' is not a PDF. Only .pdf files are allowed.",
            )

    file_paths = []

    try:
        # Save files to disk
        for file in files:
            path = os.path.join(UPLOAD_DIR, file.filename)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            file_paths.append(path)

        # Extract text
        raw_text = get_pdf_text(file_paths)
        if not raw_text.strip():
            raise HTTPException(
                status_code=422,
                detail="❌ No text extracted. PDFs may be scanned images.",
            )

        # Chunk & store
        text_chunks = get_text_chunks(raw_text)
        if not text_chunks:
            raise HTTPException(
                status_code=422,
                detail="❌ Text chunking failed. No chunks were created.",
            )

        get_vector_store(text_chunks)

        return {
            "message": "✅ PDF(s) processed successfully.",
            "files_uploaded": [f.filename for f in files],
            "total_chunks": len(text_chunks),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"❌ Server error: {str(e)}")


@app.post("/ask/", tags=["Chat"])
def ask(data: QuestionRequest):
    """
    Ask a question based on uploaded PDF content.
    """

    if not data.question.strip():
        raise HTTPException(status_code=400, detail="❌ Question cannot be empty.")

    if not os.path.exists(f"{FAISS_INDEX}/index.faiss"):
        raise HTTPException(
            status_code=404,
            detail="❌ No PDF uploaded yet. Please call /upload-pdf/ first.",
        )

    try:
        answer = ask_question(data.question)
        return {"question": data.question, "answer": answer}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"❌ Error: {str(e)}")


@app.delete("/clear/", tags=["Admin"])
def clear_all():
    """
    Delete all uploaded PDFs and reset the FAISS vector store.
    """
    try:
        shutil.rmtree(UPLOAD_DIR,  ignore_errors=True)
        shutil.rmtree(FAISS_INDEX, ignore_errors=True)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        return {"message": "✅ All uploads and vector store cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"❌ Clear failed: {str(e)}")


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)