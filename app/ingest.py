from pathlib import Path
import hashlib
import os
import re

from dotenv import load_dotenv
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

DOCUMENTS_DIR = Path(__file__).parent / "documents"
CACHE_DIR = Path(__file__).parent / ".faiss_cache"
HASH_FILE = Path(__file__).parent / ".corpus_hash"

_vector_store = None
_cached_hash = None


def get_pdf_files():
    return sorted(DOCUMENTS_DIR.glob("*.pdf"))


def get_embeddings():
    # Free local embeddings: no API key or credits needed.
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def page_number(doc):
    doc_items = doc.metadata.get("dl_meta", {}).get("doc_items", [])

    for item in doc_items:
        for prov in item.get("prov", []):
            return max(1, prov.get("page_no", 1))

    return 1


def extract_header_metadata(pdf_path, documents):
    text = "\n".join(doc.page_content for doc in documents)
    header = "\n".join(text.splitlines()[:20])

    metadata = {
        "source": pdf_path.name,
        "doc_id": "UNKNOWN",
        "title": pdf_path.stem,
        "version": "",
        "published_date": "",
        "status": "unknown",
        "department": "",
        "trust_level": "unknown",
        "superseded_by": "",
        "supersedes": "",
    }

    def find(pattern):
        match = re.search(
            pattern,
            header,
            re.IGNORECASE | re.DOTALL
        )
        return match.group(1).strip() if match else ""

    # Extract document ID.
    doc_id = find(r"Document ID\s*:\s*([A-Z0-9-]+)")
    if doc_id:
        metadata["doc_id"] = doc_id

    # Extract title.
    title = find(
        r"Title\s*:\s*(.*?)(?=\s*(?:[-·]\s*)?(?:Version|Published Date|Status|Department|Trust Level)\s*:|[\r\n]|$)"
    )
    if title:
        metadata["title"] = title

    # Extract version.
    version = find(r"Version\s*:?\s*([0-9][\w.-]*)")
    if version:
        metadata["version"] = version

    # Extract publication date.
    published = find(
        r"Published(?: Date)?\s*:?\s*(\d{4}-\d{2}-\d{2})"
    )
    if published:
        metadata["published_date"] = published

    # Extract document status.
    status = find(r"Status\s*:?\s*([A-Za-z_]+)")
    if status:
        metadata["status"] = status

    # Extract department, including wrapped names.
    department = find(
        r"Department\s*:\s*(.*?)(?=\s*\|\s*Trust Level\s*:|[\r\n]+\s*[-·]?\s*Trust Level\s*:|$)"
    )
    if department:
        metadata["department"] = " ".join(department.split())

    # Extract trust level.
    trust = find(r"Trust Level\s*:\s*([A-Za-z_]+)")
    if trust:
        metadata["trust_level"] = trust

    # Identify documents that have been superseded.
    superseded_by = find(
        r"Superseded By\s*:\s*([A-Z0-9-]+)"
    )
    if superseded_by:
        metadata["superseded_by"] = superseded_by

    # Identify documents that supersede older documents.
    supersedes = find(
        r"Supersedes\s*:\s*([A-Z0-9-]+)"
    )
    if supersedes:
        metadata["supersedes"] = supersedes

    #  warn if the header could not be read properly.
    if metadata["doc_id"] == "UNKNOWN" or not metadata["version"]:
        print(
            f"WARNING: could not read full header metadata from "
            f"{pdf_path.name} (doc_id={metadata['doc_id']}, "
            f"version={metadata['version']!r})"
        )

    return metadata


def add_metadata(documents, metadata):
    for doc in documents:
        doc.metadata.update(metadata)
        doc.metadata["page"] = page_number(doc)

        #  drop bulky Docling metadata once the page is saved.
        doc.metadata.pop("dl_meta", None)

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

        loader = DoclingLoader(
            file_path=str(pdf_file),
            export_type=ExportType.DOC_CHUNKS
        )

        documents = loader.load()

        metadata = extract_header_metadata(pdf_file, documents)
        documents = add_metadata(documents, metadata)

        chunks = split_documents(documents)
        all_chunks.extend(chunks)

    print("Total chunks created:", len(all_chunks))

    return all_chunks


def compute_corpus_hash():
    hasher = hashlib.sha256()

    for pdf_file in get_pdf_files():
        hasher.update(pdf_file.name.encode())
        hasher.update(pdf_file.read_bytes())

    # rebuild if processing settings or embedding model change.
    hasher.update(
        b"chunk_size:600:overlap:80:metadata_parser:v4:minilm"
    )

    return hasher.hexdigest()


def build_vector_store():
    print("Reading LearnBridge documents...")

    documents = ingest_documents()

    if not documents:
        raise ValueError("No PDF documents were found.")

    print("Creating FAISS vector store...")

    vector_store = FAISS.from_documents(
        documents,
        get_embeddings()
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(CACHE_DIR))

    print("FAISS vector store saved!")

    return vector_store


def get_vectorstore():
    global _vector_store, _cached_hash

    current_hash = compute_corpus_hash()

    # Reuse the vector store already loaded in memory.
    if _vector_store is not None and _cached_hash == current_hash:
        return _vector_store

    # Load the saved index if the PDFs have not changed.
    if (
        HASH_FILE.exists()
        and HASH_FILE.read_text().strip() == current_hash
        and (CACHE_DIR / "index.faiss").exists()
        and (CACHE_DIR / "index.pkl").exists()
    ):
        try:
            print("Loading saved FAISS vector store...")

            _vector_store = FAISS.load_local(
                str(CACHE_DIR),
                get_embeddings(),
                allow_dangerous_deserialization=True
            )

            _cached_hash = current_hash

            print("Saved vector store loaded!")

            return _vector_store

        except Exception as error:
            print("Could not load saved index:", error)
            print("Rebuilding vector store...")

    # Rebuild if documents changed or cache is missing.
    print("Documents changed or cache is empty. Rebuilding...")

    _vector_store = build_vector_store()
    _cached_hash = current_hash

    HASH_FILE.write_text(current_hash)

    return _vector_store


# Keep the name used by the current agent.py.
def get_cached_vector_store():
    return get_vectorstore()