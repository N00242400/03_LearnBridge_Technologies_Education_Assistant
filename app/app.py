
"""
CA2 Student Starter Kit — Evidence-Based Policy Assistant

Features:
- Isolated multi-session conversations
- Session switching
- New session creation
- Individual session reset
- Structured response and evidence display
"""

import json
import uuid
import gradio as gr
from dotenv import load_dotenv

from backend_contract import ask_agent

load_dotenv(override=True)


def new_session_id():
    return f"session-{uuid.uuid4().hex}"


def init_sessions():
    return {
        "Session A": {
            "id": new_session_id(),
            "history": []
        },
        "Session B": {
            "id": new_session_id(),
            "history": []
        },
    }


def format_status(resp):
    status = resp.get("status", "abstained").upper()
    lines = [f"**Status:** `{status}`"]

    if resp.get("requires_human_review"):
        reason = (
            resp.get("escalation_reason")
            or "Specialist human review required."
        )
        lines.append(f"\n> **Human Review Required:** {reason}")

    return "\n".join(lines)


def format_citations(evidence):
    if not evidence:
        return "*No supporting citations returned for this turn.*"

    blocks = []

    for i, ev in enumerate(evidence, start=1):
        meta = f"Page {ev.get('page', '?')}"

        if ev.get("version"):
            meta += f", v{ev['version']}"

        if ev.get("published_date"):
            meta += f", {ev['published_date']}"

        blocks.append(
            f"**{i}. `{ev.get('doc_id', '?')}` ({meta})**\n"
            f"- **Claim:** {ev.get('claim', '')}\n"
            f"- **Quote:** *\"{ev.get('quote', '')}\"*"
        )

    return "\n\n".join(blocks)


def format_uncertainties(items):
    return (
        "\n".join(f"- {item}" for item in items)
        if items else "*None*"
    )


def handle_message(user_message, label, sessions):

    # Copy the session dictionary before updating Gradio state.
    sessions = dict(sessions)
    sess = dict(sessions[label])

    if not user_message or not user_message.strip():
        return (
            "",
            sess["history"],
            sessions,
            "*Ready*",
            "*None*",
            "*None*",
            "{}"
        )

    response = ask_agent(
        question=user_message,
        session_id=sess["id"]
    )

    sess["history"] = sess["history"] + [
        {"role": "user", "content": user_message},
        {
            "role": "assistant",
            "content": response["answer"]
        },
    ]

    sessions[label] = sess

    return (
        "",
        sess["history"],
        sessions,
        format_status(response),
        format_citations(response.get("evidence", [])),
        format_uncertainties(response.get("uncertainties", [])),
        json.dumps(response, indent=2),
    )


def switch_session(label, sessions):

    sess = sessions[label]

    return (
        sess["history"],
        f"Active `session_id`: `{sess['id']}`",
        "*Switched session*",
        "*None*",
        "*None*",
        "{}"
    )


def create_new_session(sessions):

    sessions = dict(sessions)

    label = f"Session {len(sessions) + 1}"
    session_id = new_session_id()

    sessions[label] = {
        "id": session_id,
        "history": []
    }

    return (
        gr.update(
            choices=list(sessions.keys()),
            value=label
        ),
        sessions,
        [],
        f"Active `session_id`: `{session_id}`",
        "*New isolated session*",
        "*None*",
        "*None*",
        "{}"
    )


def reset_current_session(label, sessions):

    sessions = dict(sessions)

    # Replace the current session with a fresh memory thread.
    session_id = new_session_id()

    sessions[label] = {
        "id": session_id,
        "history": []
    }

    return (
        [],
        sessions,
        f"Active `session_id`: `{session_id}`",
        "*Current conversation reset*",
        "*None*",
        "*None*",
        "{}"
    )


with gr.Blocks(
    title="CA2 Evidence-Based Policy Assistant"
) as demo:

    sessions_state = gr.State(init_sessions())

    gr.Markdown(
        "## CA2 Evidence-Based Policy Assistant "
        "*(Core Starter Frontend)*"
    )

    with gr.Row():

        session_dd = gr.Dropdown(
            label="Session (Isolated Memory)",
            choices=["Session A", "Session B"],
            value="Session A",
            scale=3
        )

        new_session_btn = gr.Button(
            "+ New Isolated Session",
            scale=1
        )

        reset_session_btn = gr.Button(
            "Reset Current Session",
            scale=1
        )

        session_label = gr.Markdown(
            "Active `session_id`: *(initialising)*"
        )

    with gr.Row():

        with gr.Column(scale=6):

            chatbot = gr.Chatbot(
                label="Conversation",
                height=380
            )

            msg_box = gr.Textbox(
                label="Ask a policy question",
                placeholder="Type your question and press Enter..."
            )

            send_btn = gr.Button(
                "Send",
                variant="primary"
            )

        with gr.Column(scale=5):

            gr.Markdown("### Grounding Status & Escalation")

            status_md = gr.Markdown(
                "*Send a message to view grounding status.*"
            )

            gr.Markdown("### Supporting Citations")

            citations_md = gr.Markdown("*None*")

            gr.Markdown("### Uncertainties & Missing Details")

            uncertainties_md = gr.Markdown("*None*")

            with gr.Accordion(
                "Raw Structured Response JSON",
                open=False
            ):
                raw_json = gr.Code(
                    language="json",
                    value="{}"
                )

    demo.load(
        fn=lambda sessions: (
            f"Active `session_id`: "
            f"`{sessions['Session A']['id']}`"
        ),
        inputs=[sessions_state],
        outputs=[session_label]
    )

    outputs = [
        msg_box,
        chatbot,
        sessions_state,
        status_md,
        citations_md,
        uncertainties_md,
        raw_json
    ]

    msg_box.submit(
        handle_message,
        inputs=[msg_box, session_dd, sessions_state],
        outputs=outputs
    )

    send_btn.click(
        handle_message,
        inputs=[msg_box, session_dd, sessions_state],
        outputs=outputs
    )

    session_dd.change(
        switch_session,
        inputs=[session_dd, sessions_state],
        outputs=[
            chatbot,
            session_label,
            status_md,
            citations_md,
            uncertainties_md,
            raw_json
        ]
    )

    new_session_btn.click(
        create_new_session,
        inputs=[sessions_state],
        outputs=[
            session_dd,
            sessions_state,
            chatbot,
            session_label,
            status_md,
            citations_md,
            uncertainties_md,
            raw_json
        ]
    )

    reset_session_btn.click(
        reset_current_session,
        inputs=[session_dd, sessions_state],
        outputs=[
            chatbot,
            sessions_state,
            session_label,
            status_md,
            citations_md,
            uncertainties_md,
            raw_json
        ]
    )


if __name__ == "__main__":
    demo.launch()
