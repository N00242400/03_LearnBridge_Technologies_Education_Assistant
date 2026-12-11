
"""
LearnBridge — Education Policy Assistant
Modern Gradio 6 Frontend
"""

import json
import uuid
import html

import gradio as gr
from dotenv import load_dotenv

from backend_contract import ask_agent

load_dotenv(override=True)


# --------------------------------------------------
# SESSION MANAGEMENT
# --------------------------------------------------

def new_session_id():
    return f"session-{uuid.uuid4().hex}"


def init_sessions():
    return {
        "Session A": {"id": new_session_id(), "history": []},
        "Session B": {"id": new_session_id(), "history": []},
    }


# --------------------------------------------------
# RESPONSE FORMATTING
# --------------------------------------------------

def format_status(resp):
    status = resp.get("status", "abstained").lower()

    labels = {
        "supported": ("SUPPORTED", "status-supported"),
        "abstained": ("INSUFFICIENT EVIDENCE", "status-abstained"),
        "conflict_detected": ("CONFLICT DETECTED", "status-conflict"),
    }

    label, css_class = labels.get(
        status,
        (status.replace("_", " ").upper(), "status-neutral")
    )

    result = (
        f'<span class="status-badge {css_class}">'
        f'{html.escape(label)}</span>'
    )

    if resp.get("requires_human_review"):
        reason = (
            resp.get("escalation_reason")
            or "Specialist human review required."
        )

        result += f"""
        <div class="review-alert">
            <strong>Human review required</strong>
            <p>{html.escape(str(reason))}</p>
        </div>
        """

    return result


def format_citations(evidence):
    if not evidence:
        return """
        <div class="empty-evidence">
            No supporting citations were returned for this response.
        </div>
        """

    blocks = []

    for i, ev in enumerate(evidence, start=1):

        doc_id = html.escape(str(ev.get("doc_id", "Unknown document")))
        page = html.escape(str(ev.get("page", "?")))
        version = html.escape(str(ev.get("version", "")))
        published = html.escape(str(ev.get("published_date", "")))
        claim = html.escape(str(ev.get("claim", "")))
        quote = html.escape(str(ev.get("quote", "")))

        metadata = f"Page {page}"

        if version:
            metadata += f" · Version {version}"

        if published:
            metadata += f" · {published}"

        blocks.append(f"""
        <details class="evidence-card">
            <summary>
                <span class="source-number">{i}</span>
                <span class="source-name">{doc_id}</span>
                <span class="source-page">{metadata}</span>
            </summary>

            <div class="evidence-content">
                <p><strong>Claim</strong></p>
                <p>{claim}</p>

                <p><strong>Supporting excerpt</strong></p>
                <blockquote>{quote}</blockquote>
            </div>
        </details>
        """)

    return "\n".join(blocks)


def format_uncertainties(items):
    if not items:
        return """
        <div class="empty-evidence">
            No uncertainties reported.
        </div>
        """

    return "\n".join(
        f'<div class="uncertainty-item">'
        f'{html.escape(str(item))}</div>'
        for item in items
    )


# --------------------------------------------------
# CHAT FUNCTION
# --------------------------------------------------

def handle_message(user_message, label, sessions):

    sessions = dict(sessions)
    sess = dict(sessions[label])

    if not user_message or not user_message.strip():
        return (
            "",
            sess["history"],
            sessions,
            format_status({"status": "abstained"}),
            format_citations([]),
            format_uncertainties([]),
            "{}"
        )

    try:
        response = ask_agent(
            question=user_message,
            session_id=sess["id"]
        )

        response = response or {}

        answer = response.get(
            "answer",
            "I could not generate an answer."
        )

    except Exception as error:

        response = {
            "status": "abstained",
            "answer": (
                "Sorry, I encountered an error while processing "
                "your question. Please try again."
            ),
            "evidence": [],
            "uncertainties": [str(error)],
            "requires_human_review": False
        }

        answer = response["answer"]

    sess["history"] = sess["history"] + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": answer},
    ]

    sessions[label] = sess

    return (
        "",
        sess["history"],
        sessions,
        format_status(response),
        format_citations(response.get("evidence", [])),
        format_uncertainties(response.get("uncertainties", [])),
        json.dumps(response, indent=2, ensure_ascii=False)
    )


# --------------------------------------------------
# SESSION SWITCHING
# --------------------------------------------------

def switch_session(label, sessions):

    sess = sessions[label]

    return (
        sess["history"],
        f"Active session: `{label}`",
        format_status({"status": "abstained"}),
        format_citations([]),
        format_uncertainties([]),
        "{}"
    )


def create_new_session(sessions):

    sessions = dict(sessions)

    number = 1

    while f"Session {number}" in sessions:
        number += 1

    label = f"Session {number}"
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
        f"Active session: `{label}`",
        format_status({"status": "abstained"}),
        format_citations([]),
        format_uncertainties([]),
        "{}"
    )


def reset_current_session(label, sessions):

    sessions = dict(sessions)

    session_id = new_session_id()

    sessions[label] = {
        "id": session_id,
        "history": []
    }

    return (
        [],
        sessions,
        f"Active session: `{label}`",
        format_status({"status": "abstained"}),
        format_citations([]),
        format_uncertainties([]),
        "{}"
    )


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.gradio-container {
    font-family: 'DM Sans', sans-serif !important;
    background: #f5f7fb !important;
    max-width: 1500px !important;
}

#app-header {
    background: #17243b;
    border-radius: 16px;
    padding: 22px 28px;
    color: white;
    margin-bottom: 18px;
}

#app-header h1 {
    color: white !important;
    font-size: 27px !important;
    margin: 0 !important;
    font-weight: 800;
}

#app-header p {
    color: #c5d0e3 !important;
    margin: 5px 0 0 0 !important;
    font-size: 13px;
}

#sidebar {
    background: #17243b;
    border-radius: 16px;
    padding: 18px !important;
    min-height: 650px;
}

#sidebar h3,
#sidebar p,
#sidebar label {
    color: #d3dced !important;
}

#sidebar button {
    border-radius: 9px !important;
}

#main-chat,
#evidence-panel {
    background: white;
    border: 1px solid #e6eaf1;
    border-radius: 16px;
    padding: 18px !important;
}

#main-chat h3,
#evidence-panel h3 {
    color: #17243b !important;
}

#chatbot {
    border-radius: 12px;
}

#chatbot .message {
    font-size: 14px !important;
}

#message-box textarea {
    border-radius: 12px !important;
    background: #f8fafc !important;
}

#send-button {
    background: #334c9c !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

#send-button:hover {
    background: #253b82 !important;
}

.status-badge {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.5px;
    margin: 8px 0;
}

.status-supported {
    background: #dcfce7;
    color: #166534;
}

.status-abstained {
    background: #fff3cd;
    color: #856404;
}

.status-conflict {
    background: #fee2e2;
    color: #991b1b;
}

.status-neutral {
    background: #e2e8f0;
    color: #334155;
}

.review-alert {
    background: #fff1f0;
    border: 1px solid #fecaca;
    border-left: 4px solid #dc2626;
    border-radius: 9px;
    padding: 12px;
    margin-top: 12px;
    color: #991b1b;
}

.review-alert p {
    margin-bottom: 0;
    font-size: 13px;
}

.evidence-card {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    margin: 10px 0;
    background: #f8fafc;
    overflow: hidden;
}

.evidence-card summary {
    cursor: pointer;
    padding: 13px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 9px;
    font-size: 12px;
    font-weight: 600;
    color: #17243b;
}

.source-number {
    background: #e0e7ff;
    color: #334c9c;
    padding: 5px 9px;
    border-radius: 6px;
}

.source-name {
    font-weight: 700;
    flex: 1;
    overflow-wrap: anywhere;
}

.source-page {
    color: #64748b;
    font-size: 11px;
    font-weight: 400;
}

.evidence-content {
    border-top: 1px solid #e2e8f0;
    padding: 12px;
    font-size: 13px;
    color: #334155;
}

.evidence-content blockquote {
    border-left: 3px solid #647ac1;
    background: #eef2ff;
    padding: 12px;
    margin: 8px 0;
    border-radius: 5px;
}

.uncertainty-item {
    background: #fff7ed;
    border: 1px solid #fed7aa;
    color: #9a3412;
    border-radius: 8px;
    padding: 10px;
    margin: 7px 0;
    font-size: 13px;
}

.empty-evidence {
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    color: #64748b;
    padding: 13px;
    border-radius: 9px;
    font-size: 12px;
}

#session-info {
    color: #64748b;
    font-size: 12px;
}

#footer {
    text-align: center;
    color: #94a3b8;
    font-size: 11px;
    padding: 15px;
}

@media (max-width: 768px) {
    #sidebar {
        min-height: auto;
    }
}
"""


# --------------------------------------------------
# APPLICATION INTERFACE
# --------------------------------------------------

with gr.Blocks(
    title="LearnBridge | Education Policy Assistant"
) as demo:

    sessions_state = gr.State(init_sessions())

    # HEADER
    gr.HTML("""
    <div id="app-header">
        <h1>🎓 LearnBridge</h1>
        <p>Education Policy Assistant · Evidence-based student support</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        # SIDEBAR
        with gr.Column(scale=2, min_width=220, elem_id="sidebar"):

            gr.Markdown("### Your workspace")
            gr.Markdown(
                "Manage your conversations and sessions."
            )

            new_session_btn = gr.Button(
                "＋  New conversation",
                variant="primary"
            )

            session_dd = gr.Dropdown(
                label="Your conversations",
                choices=["Session A", "Session B"],
                value="Session A",
                interactive=True
            )

            reset_session_btn = gr.Button(
                "↻  Reset conversation",
                variant="secondary"
            )

            gr.Markdown("---")
            gr.Markdown("### About LearnBridge")
            gr.Markdown(
                "Ask questions about academic policies, "
                "assessments, extensions and submissions."
            )

            session_label = gr.Markdown(
                "Active session: Session A",
                elem_id="session-info"
            )

        # CHAT AREA
        with gr.Column(scale=5, elem_id="main-chat"):

            gr.Markdown("### Your AI assistant")
            gr.Markdown(
                "Ask a question about your college policies "
                "and receive an evidence-based response."
            )

            chatbot = gr.Chatbot(
                label="Conversation",
                height=430,
                show_label=False,
                placeholder="Your conversation will appear here.",
                elem_id="chatbot"
            )

            msg_box = gr.Textbox(
                label="",
                placeholder="Ask LearnBridge a question...",
                lines=2,
                max_lines=5,
                elem_id="message-box"
            )

            send_btn = gr.Button(
                "Send message  ↑",
                variant="primary",
                elem_id="send-button"
            )

        # EVIDENCE PANEL
        with gr.Column(scale=3, elem_id="evidence-panel"):

            gr.Markdown("### Response status")

            status_md = gr.HTML("""
                <div class="empty-evidence">
                    Send a message to view the response status.
                </div>
            """)

            gr.Markdown("### Supporting evidence")

            citations_md = gr.HTML("""
                <div class="empty-evidence">
                    Your document citations will appear here.
                </div>
            """)

            gr.Markdown("### Uncertainties")

            uncertainties_md = gr.HTML("""
                <div class="empty-evidence">
                    No uncertainties reported yet.
                </div>
            """)

            with gr.Accordion(
                "View structured response (JSON)",
                open=False
            ):
                raw_json = gr.Code(
                    language="json",
                    value="{}",
                    label="Raw AI response"
                )

    gr.HTML("""
    <div id="footer">
        LearnBridge · Education Policy Assistant ·
        Evidence-based AI support
    </div>
    """)

    # INITIAL SESSION DISPLAY
    demo.load(
        fn=lambda sessions: "Active session: Session A",
        inputs=[sessions_state],
        outputs=[session_label]
    )

    # MESSAGE OUTPUTS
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

    # SWITCH SESSION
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

    # CREATE SESSION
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

    # RESET SESSION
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


# --------------------------------------------------
# LAUNCH
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
            neutral_hue="slate"
        ),
        css=CSS
    )
