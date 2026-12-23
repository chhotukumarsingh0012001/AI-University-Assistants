import requests
import chromadb
from sentence_transformers import SentenceTransformer

class RAGPipeline:
    def __init__(self, persist_directory="vector_db"):
        # Small embedding model: converts text into numerical vectors.
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="university_documents",
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def make_chunks(text, chunk_size=500, overlap=80):
        """Split text into overlapping character chunks."""
        text = text.strip()
        if not text:
            return []
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = max(end - overlap, start + 1)
        return chunks

    def add_pages(self, pages, source_name):
        documents, metadatas, ids = [], [], []
        for page_item in pages:
            chunks = self.make_chunks(page_item["text"])
            for chunk_index, chunk in enumerate(chunks):
                documents.append(chunk)
                metadatas.append({
                    "source": source_name,
                    "page": int(page_item["page"])
                })
                ids.append(f"{source_name}_p{page_item['page']}_c{chunk_index}")
        if not documents:
            return 0

        embeddings = self.embedding_model.encode(
            documents, normalize_embeddings=True
        ).tolist()

        # Upsert makes re-uploading the same PDF safe.
        self.collection.upsert(
            ids=ids, documents=documents,
            metadatas=metadatas, embeddings=embeddings
        )
        return len(documents)

    def check_ollama(self, model_name):
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            response.raise_for_status()
            models = [item.get("name", "") for item in response.json().get("models", [])]
            found = any(m == model_name or m.startswith(model_name + ":") for m in models)
            if found:
                return True, f"Ollama is running and model '{model_name}' is available."
            return False, f"Ollama is running, but '{model_name}' was not found. Run: ollama pull {model_name}"
        except requests.RequestException:
            return False, "Cannot connect to Ollama. Start the Ollama application and try again."

    def retrieve(self, question, top_k=4):
        if self.collection.count() == 0:
            return []
        query_embedding = self.embedding_model.encode(
            [question], normalize_embeddings=True
        ).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )
        retrieved = []
        for document, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            retrieved.append({
                "text": document,
                "source": metadata.get("source", "Unknown PDF"),
                "page": metadata.get("page", "?"),
                "distance": distance
            })
        return retrieved

    def ask(self, question, model_name="llama3.2"):
        sources = self.retrieve(question, top_k=4)
        if not sources:
            return {
                "answer": "",
                "sources": [],
                "message": "No indexed document text was found. Upload and process university PDF files first."
            }

        context_parts = []
        for index, item in enumerate(sources, start=1):
            context_parts.append(
                f"[{index}] File: {item['source']}, Page: {item['page']}\n{item['text']}"
            )
        context = "\n\n".join(context_parts)

        prompt = f"""You are an AI University Assistant.
Answer the user's question using ONLY the context below.
If the context does not contain enough information, clearly say:
"I could not find this information in the uploaded university documents."
Do not guess or use outside knowledge.
Cite the supporting source using [1], [2], etc.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model_name, "prompt": prompt, "stream": False},
                timeout=180
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()
            return {"answer": answer, "sources": sources, "message": ""}
        except requests.RequestException as error:
            return {
                "answer": "",
                "sources": sources,
                "message": f"Could not generate an answer from Ollama: {error}. Check that Ollama is running and the model is installed."
            }
