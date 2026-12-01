
from agent import ask_agent as run_agent


def ask_agent(message: str, session_id: str) -> dict:
    """
    Send the student's question to the LearnBridge AI agent.
    """

    result = run_agent(
        question=message,
        session_id=session_id
    )

    return result
