import os
from typing import Optional, List
import anthropic
import chromadb
from chromadb.utils import embedding_functions


class RAGQuery:
    def __init__(self, db_path: str = "./chroma_db", model: str = "claude-sonnet-4-6"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.ef,
        )
        self.anthropic = anthropic.Anthropic()
        self.model = model

    def search(self, question: str, n_results: int = 5, tag_filter: Optional[str] = None) -> List[dict]:
        where = {"tags": {"$contains": tag_filter}} if tag_filter else None
        kwargs = {
            "query_texts": [question],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        chunks = []
        for i, doc in enumerate(results["documents"][0]):
            chunks.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return chunks

    def query(self, question: str, n_results: int = 5, tag_filter: Optional[str] = None) -> str:
        chunks = self.search(question, n_results=n_results, tag_filter=tag_filter)
        if not chunks:
            return "No relevant documents found."

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            context_parts.append(
                f"[{i}] Source: {meta['filename']} (tags: {meta['tags']})\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = (
            f"You are a helpful assistant. Answer the question based on the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )

        message = self.anthropic.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
