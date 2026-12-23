import streamlit as st
from pathlib import Path
from modules.pdf_loader import extract_pdf_pages
from modules.rag_pipeline import RAGPipeline

st.set_page_config(page_title="AI University Assistant", page_icon="🎓", layout="wide")
st.title("🎓 AI University Assistant")
st.caption("Ask questions from your university PDFs. Answers are grounded in retrieved document passages.")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DB_DIR = Path("vector_db")
DB_DIR.mkdir(exist_ok=True)

@st.cache_resource
def load_pipeline():
    return RAGPipeline(persist_directory=str(DB_DIR))

pipeline = load_pipeline()

with st.sidebar:
    st.header("1. Add university documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )
    if st.button("Process uploaded PDFs", type="primary", disabled=not uploaded_files):
        added = 0
        with st.spinner("Reading PDFs and creating searchable document chunks..."):
            for uploaded in uploaded_files:
                safe_name = Path(uploaded.name).name
                destination = DATA_DIR / safe_name
                destination.write_bytes(uploaded.getvalue())
                pages = extract_pdf_pages(destination)
                added += pipeline.add_pages(pages, source_name=safe_name)
        st.success(f"Processed {len(uploaded_files)} PDF(s). Added {added} text chunks.")
    st.divider()
    st.header("2. Model settings")
    model_name = st.text_input("Ollama model", value="llama3.2")
    st.caption("Make sure this model is installed in Ollama.")
    if st.button("Check Ollama"):
        ok, message = pipeline.check_ollama(model_name)
        (st.success if ok else st.error)(message)

    st.divider()
    st.caption("Tip: Upload official syllabus, handbook, examination and policy PDFs.")

st.header("Ask a question")
question = st.text_area(
    "Enter your university-related question",
    placeholder="Example: What is the attendance requirement?",
    height=90
)
if st.button("Get answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching documents and generating an answer..."):
            result = pipeline.ask(question.strip(), model_name=model_name)
        if result["answer"]:
            st.subheader("Answer")
            st.write(result["answer"])
            st.subheader("Retrieved sources")
            if result["sources"]:
                for i, source in enumerate(result["sources"], start=1):
                    with st.expander(f"[{i}] {source['source']} — page {source['page']}"):
                        st.write(source["text"])
            else:
                st.info("No source passages were retrieved.")
        else:
            st.warning(result["message"])

st.divider()
st.caption("This is an academic prototype. Verify important rules against the original university documents.")
