
from pathlib import Path
import hashlib
import json
import re

from dotenv import load_dotenv
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


load_dotenv()

DOCUMENTS_DIR = Path(__file__).parent / "documents"
CACHE_DIR = Path(__file__).parent / ".faiss_cache"
MANIFEST_FILE = Path(__file__).parent / ".document_manifest.json"

_vector_store = None
_cached_state = None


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

    doc_id = find(r"Document ID\s*:\s*([A-Z0-9-]+)")
    if doc_id:
        metadata["doc_id"] = doc_id

    title = find(
        r"Title\s*:\s*(.*?)(?=\s*(?:[-·]\s*)?(?:Version|Published Date|Status|Department|Trust Level)\s*:|[\r\n]|$)"
    )
    if title:
        metadata["title"] = title

    version = find(r"Version\s*:?\s*([0-9][\w.-]*)")
    if version:
        metadata["version"] = version

    published = find(
        r"Published(?: Date)?\s*:?\s*(\d{4}-\d{2}-\d{2})"
    )
    if published:
        metadata["published_date"] = published

    status = find(r"Status\s*:?\s*([A-Za-z_]+)")
    if status:
        metadata["status"] = status

    department = find(
        r"Department\s*:\s*(.*?)(?=\s*\|\s*Trust Level\s*:|[\r\n]+\s*[-·]?\s*Trust Level\s*:|$)"
    )
    if department:
        metadata["department"] = " ".join(department.split())

    trust = find(r"Trust Level\s*:\s*([A-Za-z_]+)")
    if trust:
        metadata["trust_level"] = trust

    superseded_by = find(
        r"Superseded By\s*:\s*([A-Z0-9-]+)"
    )
    if superseded_by:
        metadata["superseded_by"] = superseded_by

    supersedes = find(
        r"Supersedes\s*:\s*([A-Z0-9-]+)"
    )
    if supersedes:
        metadata["supersedes"] = supersedes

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
        doc.metadata.pop("dl_meta", None)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )

    return splitter.split_documents(documents)


def ingest_pdf(pdf_file):
    print("Processing changed PDF:", pdf_file.name)

    loader = DoclingLoader(
        file_path=str(pdf_file),
        export_type=ExportType.DOC_CHUNKS
    )

    documents = loader.load()

    metadata = extract_header_metadata(pdf_file, documents)
    documents = add_metadata(documents, metadata)

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks from {pdf_file.name}")

    return chunks


def compute_file_hash(pdf_file):
    hasher = hashlib.sha256()
    hasher.update(pdf_file.read_bytes())
    return hasher.hexdigest()


def get_current_state():
    # Record the hash of each PDF separately.
    files = {}

    for pdf_file in get_pdf_files():
        files[pdf_file.name] = compute_file_hash(pdf_file)

    # Changing these settings requires a complete rebuild.
    settings = (
        "chunk_size:600:"
        "overlap:80:"
        "metadata_parser:v4:"
        "minilm"
    )

    return {
        "settings": settings,
        "files": files
    }


def save_manifest(state):
    MANIFEST_FILE.write_text(
        json.dumps(state, indent=4)
    )


def load_manifest():
    if not MANIFEST_FILE.exists():
        return None

    try:
        return json.loads(MANIFEST_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def remove_document_chunks(vector_store, filenames):
    # Find the FAISS IDs belonging to the PDFs being removed.
    ids_to_delete = []

    for faiss_id in vector_store.index_to_docstore_id.values():
        document_id = str(faiss_id)
        document = vector_store.docstore.search(document_id)

        if (
            isinstance(document, Document)
            and document.metadata.get("source") in filenames
        ):
            ids_to_delete.append(document_id)

    if ids_to_delete:
        vector_store.delete(ids=ids_to_delete)
        print(
            f"Removed {len(ids_to_delete)} old chunks "
            f"from {len(filenames)} PDF(s)."
        )


def build_vector_store():
    print("Building a new FAISS vector store...")

    all_chunks = []

    for pdf_file in get_pdf_files():
        all_chunks.extend(ingest_pdf(pdf_file))

    if not all_chunks:
        raise ValueError("No PDF documents or chunks were found.")

    print("Total chunks created:", len(all_chunks))

    return FAISS.from_documents(
        all_chunks,
        get_embeddings()
    )


def get_vectorstore():
    global _vector_store, _cached_state

    current_state = get_current_state()

    if not current_state["files"]:
        raise ValueError("No PDF documents were found.")

    # Reuse the in-memory vector store if nothing has changed.
    if (
        _vector_store is not None
        and _cached_state == current_state
    ):
        return _vector_store

    previous_state = load_manifest()

    index_exists = (
        (CACHE_DIR / "index.faiss").exists()
        and (CACHE_DIR / "index.pkl").exists()
    )

    # Load the existing index if it is available.
    if previous_state is not None and index_exists:
        try:
            print("Loading existing FAISS vector store...")

            vector_store = FAISS.load_local(
                str(CACHE_DIR),
                get_embeddings(),
                allow_dangerous_deserialization=True
            )

            # If processing settings changed, rebuild everything.
            if previous_state.get("settings") != current_state["settings"]:
                print("Processing settings changed. Rebuilding all PDFs.")
                vector_store = build_vector_store()

            else:
                old_files = previous_state.get("files", {})
                new_files = current_state["files"]

                changed_files = [
                    name for name, file_hash in new_files.items()
                    if old_files.get(name) != file_hash
                ]

                deleted_files = [
                    name for name in old_files
                    if name not in new_files
                ]

                files_to_update = changed_files + deleted_files

                if not files_to_update:
                    print("No PDF changes detected. Using saved index.")

                    _vector_store = vector_store
                    _cached_state = current_state

                    return _vector_store

                print("Changed PDFs:", changed_files)
                print("Deleted PDFs:", deleted_files)

                # Remove old chunks for changed or deleted PDFs.
                remove_document_chunks(
                    vector_store,
                    files_to_update
                )

                # Only process PDFs that are new or have changed.
                for filename in changed_files:
                    pdf_file = DOCUMENTS_DIR / filename
                    new_chunks = ingest_pdf(pdf_file)

                    if new_chunks:
                        vector_store.add_documents(new_chunks)

                print("Incremental FAISS update complete.")

        except Exception as error:
            print("Could not update saved index:", error)
            print("Rebuilding the complete vector store...")
            vector_store = build_vector_store()

    else:
        print("No existing index found. Processing all PDFs.")
        vector_store = build_vector_store()

    # Save the updated index and its per-document hashes.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(CACHE_DIR))
    save_manifest(current_state)

    print("FAISS vector store saved!")

    _vector_store = vector_store
    _cached_state = current_state

    return _vector_store


# Keep the name used by the current agent.py.
def get_cached_vector_store():
    return get_vectorstore()
