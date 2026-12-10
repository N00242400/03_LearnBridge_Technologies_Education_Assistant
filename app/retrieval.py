from ingest import get_vectorstore

CHUNKS_PER_DOC = 2


def baseline_search(query: str, k: int = 3, candidate_k: int = None):
    """Original similarity search, retained for baseline evaluation."""
    vector_store = get_vectorstore()
    return vector_store.similarity_search(query, k=k)


def version_aware_search(
    query: str,
    k: int = 3,
    candidate_k: int = 30
):
    """
    Improved policy retrieval.

    - Uses similarity as the main ranking factor.
    - Prioritises current authoritative documents.
    - Penalises documents explicitly superseded by another version.
    - Keeps up to two chunks per document.
    - Includes linked historical versions for comparison questions.
    - Excludes unverified user content.
    """

    vector_store = get_vectorstore()

    results = vector_store.similarity_search_with_score(
        query,
        k=candidate_k
    )

    if not results:
        return []

    chunks_by_document = {}

    for document, distance in results:
        metadata = document.metadata

        if metadata.get("trust_level", "").lower() == (
            "unverified_user_content"
        ):
            continue

        doc_id = metadata.get("doc_id", "UNKNOWN")

        chunks_by_document.setdefault(doc_id, []).append(
            (document, distance)
        )

    if not chunks_by_document:
        return []

    # Keep the two most relevant chunks from each document.
    for doc_id in chunks_by_document:
        chunks_by_document[doc_id].sort(
            key=lambda item: item[1]
        )

        chunks_by_document[doc_id] = (
            chunks_by_document[doc_id][:CHUNKS_PER_DOC]
        )

    def adjusted_score(item):
        document, distance = item
        metadata = document.metadata

        trust = metadata.get("trust_level", "").lower()
        status = metadata.get("status", "").lower()

        score = distance

        if trust == "authoritative":
            score -= 0.02

        if status == "current":
            score -= 0.02
        elif status == "partially_superseded":
            score += 0.02
        elif status in ("archived_record", "superseded"):
            score += 0.05

        # Explicit supersession relationships take priority.
        if metadata.get("superseded_by"):
            score += 0.30

        if metadata.get("supersedes"):
            score -= 0.05

        return score

    # Rank documents using their best matching chunk.
    ranked_ids = sorted(
        chunks_by_document,
        key=lambda doc_id: adjusted_score(
            chunks_by_document[doc_id][0]
        )
    )

    comparison_terms = (
        "original",
        "amended",
        "amendment",
        "conflicting",
        "conflict",
        "superseded",
        "supersedes",
        "different versions",
        "which version",
        "old",
        "previous",
        "earlier",
        "still",
    )

    query_lower = query.lower()

    asks_for_comparison = any(
        term in query_lower
        for term in comparison_terms
    )

    selected_ids = ranked_ids[:k]

    # Include linked historical documents for comparison questions.
    if asks_for_comparison:
        for doc_id in list(selected_ids):
            metadata = chunks_by_document[doc_id][0][0].metadata

            related_ids = (
                metadata.get("supersedes", ""),
                metadata.get("superseded_by", "")
            )

            for related_id in related_ids:
                if (
                    related_id
                    and related_id not in selected_ids
                    and related_id in chunks_by_document
                ):
                    if len(selected_ids) >= k:
                        selected_ids.pop()

                    selected_ids.append(related_id)

    selected = []

    for doc_id in selected_ids:
        for document, _ in chunks_by_document[doc_id]:
            selected.append(document)

    return selected
