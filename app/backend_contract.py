
from agent import ask_agent_text


def ask_agent(question: str, session_id: str) -> dict:
    """
    Send a question to the LearnBridge agent and return
    its structured response with evidence from this turn.
    """

    response, docs = ask_agent_text(
        question=question,
        session_id=session_id
    )

    # Add retrieved document details for the frontend
    response["retrieved_documents"] = [
        {
            "doc_id": doc.metadata.get("doc_id", "UNKNOWN"),
            "page": doc.metadata.get("page", 1),
            "version": doc.metadata.get("version", ""),
            "published_date": doc.metadata.get("published_date", ""),
        }
        for doc in docs
    ]

    return response
