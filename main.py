import argparse
import os
import sys
from pathlib import Path


def cmd_ingest(args):
    from ingest import Ingester
    ingester = Ingester()
    target = Path(args.path)
    if target.is_dir():
        files = [f for f in target.rglob("*") if f.is_file()]
    else:
        files = [target]
    for f in files:
        try:
            ingester.ingest(str(f), tags=args.tags or [])
        except Exception as e:
            print(f"Skipping {f.name}: {e}")


def cmd_list(args):
    from ingest import Ingester
    ingester = Ingester()
    docs = ingester.list_documents()
    if not docs:
        print("No documents ingested yet.")
        return
    print(f"{'Filename':<40} {'Tags'}")
    print("-" * 70)
    for doc in docs:
        print(f"{doc['filename']:<40} {doc['tags']}")


def cmd_query(args):
    from query import RAGQuery
    raq = RAGQuery()
    answer = raq.query(args.question, n_results=args.n, tag_filter=args.tag)
    print(answer)


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or directory")
    p_ingest.add_argument("path", help="File or directory path to ingest")
    p_ingest.add_argument("--tags", nargs="*", default=[], help="Additional tags")

    p_query = sub.add_parser("query", help="Ask a question")
    p_query.add_argument("question", help="Question to ask")
    p_query.add_argument("--tag", default=None, help="Filter by tag")
    p_query.add_argument("--n", type=int, default=5, help="Number of chunks to retrieve")

    sub.add_parser("list", help="List ingested documents")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "list":
        cmd_list(args)


if __name__ == "__main__":
    main()
