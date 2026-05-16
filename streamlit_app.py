import streamlit as st
import os
from rag_pipeline import (
    get_pdf_text,
    get_text_chunks,
    get_vector_store,
    ask_question
)

FAISS_INDEX = "faiss_index"


def main():
    st.set_page_config(page_title="Chat PDF AI", page_icon="📄")
    st.header("📄 Chat with PDF using Gemini 💁")

    if "processed" not in st.session_state:
        st.session_state.processed = False

    # ── Sidebar ──────────────────────────────────────────────
    with st.sidebar:
        st.title("📂 Upload PDF")
        pdf_docs = st.file_uploader(
            "Upload PDF files",
            accept_multiple_files=True,
            type=["pdf"]
        )

        if st.button("🚀 Submit & Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
                return

            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)

                if not raw_text.strip():
                    st.error("No text found. PDFs may be scanned images.")
                    return

                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.session_state.processed = True
                st.success(f"✅ Done! {len(text_chunks)} chunks indexed.")

        if st.session_state.processed:
            if st.button("🗑️ Clear & Reset"):
                import shutil
                shutil.rmtree(FAISS_INDEX, ignore_errors=True)
                st.session_state.processed = False
                st.rerun()

    # ── Main Chat Area ────────────────────────────────────────
    if st.session_state.processed:
        user_question = st.text_input("💬 Ask a question from your PDFs")

        if user_question:
            if not os.path.exists(f"{FAISS_INDEX}/index.faiss"):
                st.error("Vector store missing. Please re-upload PDFs.")
                return

            with st.spinner("Thinking..."):
                answer = ask_question(user_question)

            st.markdown("### 💡 Answer:")
            st.write(answer)
    else:
        st.info("👈 Upload and process PDFs from the sidebar first.")


if __name__ == "__main__":
    main()