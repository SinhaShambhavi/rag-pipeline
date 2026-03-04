import os
import csv
import argparse
from pathlib import Path
from typing import List, Optional
import chromadb
from chromadb.utils import embedding_functions


def load_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(file_path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_docx(file_path: str) -> str:
    from docx import Document
    doc = Document(file_path)
    return "\n".join(para.text for para in doc.paragraphs)


def load_csv(file_path: str) -> str:
    lines = []
    with open(file_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            lines.append(", ".join(row))
    return "\n".join(lines)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


class Ingester:
    def __init__(self, db_path: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.ef,
        )

    def ingest(self, file_path: str, tags: Optional[List[str]] = None) -> int:
        path = Path(file_path)
        ext = path.suffix.lower()
        stem = path.stem

        loaders = {
            ".txt": load_txt,
            ".md": load_txt,
            ".pdf": load_pdf,
            ".docx": load_docx,
            ".csv": load_csv,
        }
        loader = loaders.get(ext, load_txt)
        text = loader(str(path))

        auto_tags = [ext.lstrip("."), stem]
        all_tags = list(dict.fromkeys(auto_tags + (tags or [])))

        chunks = chunk_text(text)
        if not chunks:
            print(f"No content found in {file_path}")
            return 0

        ids, documents, metadatas = [], [], []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{path.resolve()}::chunk_{i}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "source": str(path.resolve()),
                "filename": path.name,
                "type": ext.lstrip("."),
                "tags": ",".join(all_tags),
                "chunk_index": i,
            })

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        print(f"Ingested {len(chunks)} chunks from {path.name}")
        return len(chunks)

    def list_documents(self) -> List[dict]:
        results = self.collection.get(include=["metadatas"])
        seen = {}
        for meta in results["metadatas"]:
            src = meta["source"]
            if src not in seen:
                seen[src] = {"source": src, "filename": meta["filename"], "tags": meta["tags"]}
        return list(seen.values())
