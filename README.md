# AI University Assistant

A local Retrieval-Augmented Generation (RAG) prototype that answers questions from uploaded university PDF documents.

## Features
- Upload and extract text from university PDF files.
- Split extracted text into overlapping chunks.
- Create embeddings with `all-MiniLM-L6-v2`.
- Store and search document chunks in ChromaDB.
- Retrieve the four most relevant chunks.
- Generate an answer locally through Ollama.
- Show source file names and page numbers.
- Instruct the model to abstain when the documents do not contain the answer.

## Technology
- Python
- Streamlit
- pypdf
- Sentence Transformers
- ChromaDB
- Ollama (default model: `llama3.2`)

## Requirements
- Python 3.11 or 3.12 recommended.
- Ollama installed and running.
- At least one Ollama model, for example `llama3.2`.
- Internet access is needed the first time to install Python packages and download the embedding model. Question answering runs locally after setup.

## Setup on Windows

Open PowerShell in this project folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3.2
ollama list
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Python 3.11 is not installed, try `py -3.12` instead. The commands use the virtual environment's Python directly, so PowerShell script activation is not required.

## How to use
1. Start Ollama.
2. Run the Streamlit command above.
3. Open the local address shown in the terminal (usually `http://localhost:8501`).
4. Upload official university PDFs in the sidebar.
5. Click **Process uploaded PDFs**.
6. Enter a question and click **Get answer**.
7. Expand the source cards to inspect the passages and page numbers.

## Important notes
- This prototype only reads text embedded in PDFs. Scanned/image-only PDFs need OCR, which is not included.
- Upload only documents you are allowed to use.
- Verify important academic or administrative decisions against the original university document.
- The test results in a project report should only be marked as passed after you actually run and verify those tests.
- `data/` and `vector_db/` are local runtime folders. Uploaded PDFs and the local vector database are excluded from Git by `.gitignore`.

## GitHub
Create a new empty GitHub repository, then run:

```powershell
git init
git add .
git commit -m "Initial AI University Assistant implementation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your own repository URL.
