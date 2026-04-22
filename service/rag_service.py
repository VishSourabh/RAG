from sentence_transformers import SentenceTransformer
import ollama
from repository.vector_store import VectorStore

class RAGService:

    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_store = VectorStore()

    # 🔹 Ingestion
    def ingest(self, documents):
        embeddings = self.model.encode(documents)
        self.vector_store.add(embeddings, documents)
        return {"message": "Documents stored successfully"}

    # 🔹 Query
    def query(self, user_query):
        query_embedding = self.model.encode([user_query])[0]

        # Step 1: Retrieve
        context_docs = self.vector_store.search(query_embedding)

        # Step 2: Build Prompt
        context = "\n".join(context_docs)

        prompt = f"""
        Answer the question based on the context below:

        Context:
        {context}

        Question:
        {user_query}
        """

        # Step 3: LLM Call (Ollama)
        response = ollama.chat(
            model='llama3',
            messages=[{"role": "user", "content": prompt}]
        )

        return {
            "answer": response['message']['content'],
            "context": context_docs
        }