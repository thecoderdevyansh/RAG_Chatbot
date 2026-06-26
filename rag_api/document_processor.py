"""
document_processor.py

Loads PDFs, DOCX, and TXT files from a directory and splits them into chunks.
Direct conversion of process_all_pdfs / process_all_docs / process_all_txts /
split_documents from the notebook.
"""

from pathlib import Path
from typing import List, Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_all_pdfs(pdf_directory: str) -> List[Any]:
    """Process all PDFs in the directory."""
    all_documents = []
    pdf_dir = Path(pdf_directory)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()
            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} pages")
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


def process_all_docs(doc_directory: str) -> List[Any]:
    """Process all Word documents (.docx) in the directory."""
    all_documents = []
    failed_files = []
    doc_dir = Path(doc_directory)

    if not doc_dir.exists():
        raise FileNotFoundError(f"Directory not found: {doc_directory}")

    # Case-insensitive match for .docx / .DOCX
    doc_files = sorted(set(doc_dir.glob("**/*.docx")) | set(doc_dir.glob("**/*.DOCX")))
    print(f"Found {len(doc_files)} DOCX files to process")

    for doc_file in doc_files:
        print(f"\nProcessing: {doc_file.name}")
        try:
            loader = Docx2txtLoader(str(doc_file))
            documents = loader.load()
            if not documents:
                print(f"WARNING: No content extracted from {doc_file.name}")
            for doc in documents:
                doc.metadata["source_file"] = doc_file.name
                doc.metadata["file_type"] = "docx"
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} document(s)")
        except Exception as e:
            print(f"ERROR: {e}")
            failed_files.append((doc_file.name, str(e)))

    print(f"\nTotal documents loaded: {len(all_documents)}")
    if failed_files:
        print(f"Failed to process {len(failed_files)} file(s):")
        for name, err in failed_files:
            print(f"  - {name}: {err}")

    return all_documents


def process_all_txts(txt_directory: str) -> List[Any]:
    """Process all text files (.txt) in the directory."""
    all_documents = []
    failed_files = []
    txt_dir = Path(txt_directory)

    if not txt_dir.exists():
        raise FileNotFoundError(f"Directory not found: {txt_directory}")

    # Case-insensitive match for .txt / .TXT
    txt_files = sorted(set(txt_dir.glob("**/*.txt")) | set(txt_dir.glob("**/*.TXT")))
    print(f"Found {len(txt_files)} TXT files to process")

    for txt_file in txt_files:
        print(f"\nProcessing: {txt_file.name}")
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            documents = loader.load()
            if not documents:
                print(f"WARNING: No content extracted from {txt_file.name}")
            for doc in documents:
                doc.metadata["source_file"] = txt_file.name
                doc.metadata["file_type"] = "txt"
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} document(s)")
        except Exception as e:
            print(f"ERROR: {e}")
            failed_files.append((txt_file.name, str(e)))

    print(f"\nTotal documents loaded: {len(all_documents)}")
    if failed_files:
        print(f"Failed to process {len(failed_files)} file(s):")
        for name, err in failed_files:
            print(f"  - {name}: {err}")

    return all_documents


def load_all_documents(data_directory: str) -> List[Any]:
    """Load PDFs, DOCX, and TXT files from a directory and combine them."""
    pdf_documents = process_all_pdfs(data_directory)
    doc_documents = process_all_docs(data_directory)
    txt_documents = process_all_txts(data_directory)

    all_documents = pdf_documents + doc_documents + txt_documents
    print(f"Total documents loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200
) -> List[Any]:
    """Split documents into smaller chunks for better RAG performance"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks