
from pathlib import Path
import hashlib
import os

from dotenv import load_dotenv
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCUMENTS_DIR = Path(__file__).parent / "documents"

_vector_store = None
_cached_hash = None

FIELD_MAP = {
    "document id": "doc_id",
    "title": "title",
    "version": "version",
    "published date": "published_date",
    "status": "status",
    "department": "department",
    "trust level": "trust_level",
}


def get_pdf_files():
    return sorted(DOCUMENTS_DIR.glob("*.pdf"))


def get_embeddings():
    return OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        check_embedding_ctx_length=False
    )


def page_number(doc):
    doc_items = doc.metadata.get("dl_meta", {}).get("doc_items", [])

    for item in doc_items:
        for prov in item.get("prov", []):
            return prov.get("page_no", 1)

    return 1


def extract_header_metadata(pdf_path):
    loader = DoclingLoader(
        file_path=str(pdf_path),
        export_type=ExportType.DOC_CHUNKS
    )

    documents = loader.load()
    text = "\n".join(doc.page_content for doc in documents)
    header = "\n".join(text.splitlines()[:15])

    metadata = {
        "source": pdf_path.name,
        "doc_id": "UNKNOWN",
        "title": pdf_path.stem,
        "version": "",
        "published_date": "",
        "status": "unknown",
        "department": "",
        "trust_level": "unknown",
    }

    for line in header.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()

            if key in FIELD_MAP:
                metadata[FIELD_MAP[key]] = value

    return metadata


def add_metadata(documents, metadata):
    for doc in documents:
        doc.metadata.update(metadata)
        doc.metadata["page"] = page_number(doc)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )

    return splitter.split_documents(documents)


def ingest_documents():
    all_chunks = []

    for pdf_file in get_pdf_files():
        print("Processing:", pdf_file.name)

        metadata = extract_header_metadata(pdf_file)

        loader = DoclingLoader(
            file_path=str(pdf_file),
            export_type=ExportType.DOC_CHUNKS
        )

        documents = loader.load()
        documents = add_metadata(documents, metadata)

        chunks = split_documents(documents)
        all_chunks.extend(chunks)

    print("Total chunks created:", len(all_chunks))

    return all_chunks


def create_vector_store(documents):
    embeddings = get_embeddings()
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents)

    return vector_store


def compute_corpus_hash():
    hasher = hashlib.sha256()

    for pdf_file in get_pdf_files():
        hasher.update(pdf_file.name.encode())
        hasher.update(pdf_file.read_bytes())

    hasher.update(b"core:600:80")

    return hasher.hexdigest()


def build_vector_store():
    print("Reading LearnBridge documents...")
    documents = ingest_documents()

    print("Creating vector store...")
    vector_store = create_vector_store(documents)

    print("Vector store ready!")

    return vector_store


def save_cache_hash():
    cache_file = Path(__file__).parent / ".corpus_hash"
    current_hash = compute_corpus_hash()

    cache_file.write_text(current_hash)

    print("Cache fingerprint saved!")


def get_cached_vector_store():
    global _vector_store, _cached_hash

    current_hash = compute_corpus_hash()

    if _vector_store is not None and _cached_hash == current_hash:
        print("Using existing vector store.")
        return _vector_store

    print("Documents changed or cache is empty. Rebuilding...")

    _vector_store = build_vector_store()
    _cached_hash = current_hash

    save_cache_hash()

    return _vector_store
