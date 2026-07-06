from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".pdf"}


def load_text(path: Path):
    content = path.read_text(encoding="utf-8", errors="ignore")
    if not content.strip():
        return []

    return [
        Document(
            page_content=content,
            metadata={"source": str(path)},
        )
    ]


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8", errors="ignore") as csv_file:
        rows = csv.DictReader(csv_file)
        content = "\n".join(
            ", ".join(f"{key}: {value}" for key, value in row.items()) for row in rows
        )

    if not content.strip():
        return []

    return [Document(page_content=content, metadata={"source": str(path)})]


def load_pdf(path: Path):
    reader = PdfReader(str(path))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(path), "page": page_number},
                )
            )

    return documents


def load_documents(documents_dir: Path):
    documents = []

    for path in documents_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        if path.suffix.lower() in {".txt", ".md"}:
            documents.extend(load_text(path))
        elif path.suffix.lower() == ".csv":
            documents.extend(load_csv(path))
        elif path.suffix.lower() == ".pdf":
            documents.extend(load_pdf(path))

    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def create_embeddings(model: str):
    return OpenAIEmbeddings(model=model)


def store_in_chroma(chunks, embeddings, persist_dir: Path, collection_name: str):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Load documents, split them, embed them, and store them in Chroma."
    )
    parser.add_argument("--documents-dir", default="documents")
    parser.add_argument("--persist-dir", default="chroma_db")
    parser.add_argument("--collection-name", default="documents")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    args = parser.parse_args()

    if args.chunk_overlap >= args.chunk_size:
        raise SystemExit("--chunk-overlap must be smaller than --chunk-size.")

    load_dotenv()

    documents_dir = Path(args.documents_dir)
    persist_dir = Path(args.persist_dir)

    if not documents_dir.exists():
        documents_dir.mkdir(parents=True)
        raise SystemExit(
            f"Created {documents_dir}. Add .txt, .md, .csv, or .pdf files there, then run again."
        )

    documents = load_documents(documents_dir)
    if not documents:
        raise SystemExit(f"No supported documents found in {documents_dir}.")

    chunks = split_documents(documents, args.chunk_size, args.chunk_overlap)
    if not chunks:
        raise SystemExit("Documents were loaded, but no text chunks were created.")

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing. Add it to .env or your environment.")

    embeddings = create_embeddings(args.embedding_model)
    store_in_chroma(chunks, embeddings, persist_dir, args.collection_name)

    print(f"Loaded {len(documents)} document(s).")
    print(f"Created {len(chunks)} chunk(s).")
    print(f"Stored embeddings in {persist_dir.resolve()}.")


if __name__ == "__main__":
    main()
