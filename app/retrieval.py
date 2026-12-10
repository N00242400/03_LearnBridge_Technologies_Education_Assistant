from ingest import get_vectorstore


def baseline_search(query: str, k: int = 3):
    """Original similarity search, retained for baseline evaluation."""
    vector_store = get_vectorstore()
    return vector_store.similarity_search(query, k=k)


def version_aware_search(
    query: str,
    k: int = 3,
    candidate_k: int = 20
):
    """
    Version-aware policy retrieval.

    Uses similarity, authority, document status and
    supersession relationships to rank official documents.

    Unverified student content is excluded from official
    policy retrieval.
    """

    vector_store = get_vectorstore()

    results = vector_store.similarity_search_with_score(
        query,
        k=candidate_k
    )

    if not results:
        return []

    # Remove unverified content and retain the best chunk
    # from each official document.
    best_by_document = {}

    for document, distance in results:
        metadata = document.metadata

        if metadata.get("trust_level", "").lower() == (
            "unverified_user_content"
        ):
            continue

        doc_id = metadata.get("doc_id", "UNKNOWN")

        if (
            doc_id not in best_by_document
            or distance < best_by_document[doc_id][1]
        ):
            best_by_document[doc_id] = (document, distance)

    candidates = list(best_by_document.values())

    if not candidates:
        return []

    available_ids = {
        document.metadata.get("doc_id")
        for document, _ in candidates
    }

    def authority_score(metadata):
        trust = metadata.get("trust_level", "").lower()
        status = metadata.get("status", "").lower()

        score = 0

        if trust == "authoritative":
            score += 5

        if status == "current":
            score += 5
        elif status == "partially_superseded":
            score += 2
        elif status in ("archived_record", "superseded"):
            score -= 3

        return score

    def relationship_score(metadata):
        score = 0

        supersedes = metadata.get("supersedes", "")
        superseded_by = metadata.get("superseded_by", "")

        if supersedes and supersedes in available_ids:
            score += 3

        if superseded_by and superseded_by in available_ids:
            score -= 2

        return score

    # Lower FAISS distance means a better similarity match.
    # Combine the original similarity order with metadata ranking.
    candidates.sort(key=lambda item: item[1])

    similarity_ranks = {
        document.metadata.get("doc_id"): rank
        for rank, (document, _) in enumerate(candidates)
    }

    def final_score(item):
        document, distance = item
        metadata = document.metadata
        doc_id = metadata.get("doc_id", "UNKNOWN")

        rank = similarity_ranks[doc_id]

        return (
            rank
            - authority_score(metadata)
            - relationship_score(metadata)
        )

    candidates.sort(key=final_score)

    return [
        document
        for document, _ in candidates[:k]
    ]
