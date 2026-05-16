from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_TOKEN", "")

FAISS_INDEX_PATH = "faiss_index"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"


def get_pdf_text(pdf_sources: list) -> str:
    """
    Accepts file paths (str) or file-like objects (Streamlit UploadedFile).
    """
    text = ""
    for pdf in pdf_sources:
        reader = PdfReader(pdf)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text


def get_text_chunks(text: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)


def get_vector_store(text_chunks: list):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.from_texts(text_chunks, embedding=embeddings)
    db.save_local(FAISS_INDEX_PATH)


def load_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def ask_question(question: str) -> str:
    db = load_vector_store()
    docs = db.similarity_search(question, k=3)
    context = " ".join([doc.page_content for doc in docs])

    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    prompt = PromptTemplate.from_template("""
    Answer the question as detailed as possible from the provided context.
    If the answer is not in the context, say:
    "answer is not available in the context"

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    final_prompt = prompt.format(context=context, question=question)
    response = model.invoke(final_prompt)
    return response.content