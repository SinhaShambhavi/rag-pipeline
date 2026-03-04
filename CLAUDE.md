# RAG Pipeline

A local RAG (Retrieval-Augmented Generation) pipeline using ChromaDB and Claude.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

## Usage

### Ingest documents
```bash
# Single file
python main.py ingest path/to/file.pdf --tags finance 2024

# Entire directory
python main.py ingest ./docs --tags project internal
```

Supported formats: `.txt`, `.md`, `.pdf`, `.docx`, `.csv`

### List ingested documents
```bash
python main.py list
```

### Query
```bash
# Basic query
python main.py query "What is the main topic?"

# Filter by tag
python main.py query "Summarize the financials" --tag finance

# Retrieve more context
python main.py query "Explain the architecture" --n 10
```

## Architecture

- `ingest.py` — document loading, chunking (word-level sliding window), ChromaDB upsert
- `query.py` — semantic search, context building, Claude API call
- `main.py` — CLI entry point (argparse subcommands)
- `chroma_db/` — local persistent vector store (gitignored)

## Extending loaders

Add a new loader function in `ingest.py`:
```python
def load_html(file_path: str) -> str:
    # parse HTML and return plain text
    ...
```

Then register it in the `loaders` dict inside `Ingester.ingest()`:
```python
loaders = {
    ...
    ".html": load_html,
}
```

## Models

The LLM model defaults to `claude-sonnet-4-6`. Change it by passing `model=` to `RAGQuery()`.
Chunk size and overlap can be adjusted in `chunk_text()` defaults.
