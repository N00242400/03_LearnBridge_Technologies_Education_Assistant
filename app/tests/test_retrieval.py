import unittest
from unittest.mock import patch
from types import SimpleNamespace

import retrieval


def make_document(
    doc_id,
    status,
    trust="authoritative",
    supersedes="",
    superseded_by="",
    content="Example policy content"
):
    return SimpleNamespace(
        page_content=content,
        metadata={
            "doc_id": doc_id,
            "status": status,
            "trust_level": trust,
            "supersedes": supersedes,
            "superseded_by": superseded_by,
        }
    )


class FakeVectorStore:

    def __init__(self, results=None):
        self.results = results or []
        self.similarity_called = False
        self.scored_search_called = False

    def similarity_search(self, query, k=3):
        self.similarity_called = True
        return [doc for doc, score in self.results[:k]]

    def similarity_search_with_score(self, query, k=20):
        self.scored_search_called = True
        return self.results[:k]


class RetrievalTests(unittest.TestCase):

    def setUp(self):

        self.current = make_document(
            "LB-DUE-02",
            "current",
            supersedes="LB-DUE-01",
            content="Current official deadline amendment."
        )

        self.old = make_document(
            "LB-DUE-01",
            "partially_superseded",
            superseded_by="LB-DUE-02",
            content="Original deadline notice."
        )

        self.unverified = make_document(
            "LB-FORUM-402",
            "archived_record",
            trust="unverified_user_content",
            content="Unverified student discussion."
        )

    def test_baseline_search_uses_similarity_search(self):

        store = FakeVectorStore([
            (self.old, 0.1),
            (self.current, 0.2),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.baseline_search("deadline")

        self.assertTrue(store.similarity_called)
        self.assertEqual(len(results), 2)

    def test_improved_search_prioritises_current_document(self):

        store = FakeVectorStore([
            (self.old, 0.1),
            (self.current, 0.2),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search(
                "deadline",
                k=2
            )

        self.assertEqual(
            results[0].metadata["doc_id"],
            "LB-DUE-02"
        )

    def test_unverified_content_is_excluded(self):

        store = FakeVectorStore([
            (self.unverified, 0.01),
            (self.current, 0.2),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search("policy")

        returned_ids = [
            doc.metadata["doc_id"]
            for doc in results
        ]

        self.assertNotIn("LB-FORUM-402", returned_ids)

    def test_keeps_limited_chunks_per_document(self):

        duplicate = make_document(
            "LB-DUE-01",
            "partially_superseded",
            superseded_by="LB-DUE-02",
            content="Another chunk from the same document."
        )

        store = FakeVectorStore([
            (self.old, 0.1),
            (duplicate, 0.2),
            (self.current, 0.3),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search(
                "deadline",
                k=3
            )

        returned_ids = [
            doc.metadata["doc_id"]
            for doc in results
        ]

        self.assertLessEqual(
            returned_ids.count("LB-DUE-01"),
            retrieval.CHUNKS_PER_DOC
        )

        self.assertEqual(
            returned_ids.count("LB-DUE-02"),
            1
        )

    def test_empty_retrieval_returns_empty_list(self):

        store = FakeVectorStore([])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search("unknown")

        self.assertEqual(results, [])

    def test_all_unverified_documents_return_empty_list(self):

        store = FakeVectorStore([
            (self.unverified, 0.01),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search("student post")

        self.assertEqual(results, [])

    def test_superseding_relationship_affects_ranking(self):

        store = FakeVectorStore([
            (self.old, 0.05),
            (self.current, 0.3),
        ])

        with patch(
            "retrieval.get_vectorstore",
            return_value=store
        ):
            results = retrieval.version_aware_search(
                "official deadline",
                k=2
            )

        self.assertEqual(
            results[0].metadata["doc_id"],
            "LB-DUE-02"
        )


if __name__ == "__main__":
    unittest.main()
