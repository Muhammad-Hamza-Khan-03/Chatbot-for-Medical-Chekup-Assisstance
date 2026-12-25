"""Minimal Gradio chat app for the medical Q&A demo, with loaders and light animation.

Each reply shows the real steps as they happen: searching MedQuAD, reading the
best passage with the fine-tuned model, then the answer streams in with its
source and the medical disclaimer in their own boxes.
"""
import inspect
import time
from typing import Iterator

from .medical_chat import DISCLAIMER, MedicalChatbot

CSS = """
.gradio-container {width: 100% !important; max-width: 860px !important; margin: 0 auto !important;}
footer {display: none !important;}
.mq-source {margin-top: 12px; padding: 8px 12px; border-radius: 10px; background: #f0fdfa;
  border: 1px solid #ccfbf1; font-size: .86rem; color: #115e59; animation: mqRise .4s ease both;}
.mq-disclaimer {margin-top: 8px; font-size: .8rem; color: #64748b; font-style: italic; animation: mqRise .5s ease both;}
.mq-declined {color: #9a3412;}
.message-row {animation: mqRise .35s ease both;}
.mq-step {display: inline-flex; align-items: center; gap: 10px; color: #0f766e; font-weight: 500;}
.mq-spin {width: 15px; height: 15px; border-radius: 50%; border: 2px solid #99f6e4;
  border-top-color: #0f766e; animation: mqSpin .8s linear infinite; display: inline-block;}
.mq-typing {display: inline-flex; gap: 4px; margin-left: 2px;}
.mq-typing i {width: 6px; height: 6px; border-radius: 50%; background: #0f766e; display: inline-block;
  animation: mqBounce 1.1s infinite ease-in-out;}
.mq-typing i:nth-child(2) {animation-delay: .15s} .mq-typing i:nth-child(3) {animation-delay: .3s}
@keyframes mqRise {from {opacity: 0; transform: translateY(8px)} to {opacity: 1; transform: none}}
@keyframes mqSpin {to {transform: rotate(360deg)}}
@keyframes mqBounce {0%, 80%, 100% {transform: scale(.6); opacity: .5} 40% {transform: scale(1); opacity: 1}}
"""


def _step(text: str) -> str:
    return f'<span class="mq-step"><span class="mq-spin"></span>{text}</span>'


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _footer(result) -> str:
    parts = []
    if result.get("answer"):
        src = result["sources"][0]
        qtype = f" · {src['qtype']}" if src.get("qtype") else ""
        parts.append(
            f'<div class="mq-source">📚 <b>Source:</b> MedQuAD (NIH), '
            f'"{_escape(str(src["question"]))}"{qtype} · match {src["score"]:.2f}</div>'
        )
    parts.append(f'<div class="mq-disclaimer">⚕️ {DISCLAIMER}</div>')
    return "\n".join(parts)


def stream_reply(
    bot: MedicalChatbot, message: str, delay: float = 0.04, min_step: float = 0.7
) -> Iterator[str]:
    """Yield what the chat bubble shows while each real step runs.

    Each step stays on screen for at least min_step seconds, so the loader
    does not flash by on a fast GPU.
    """
    start = time.time()
    yield _step("Searching 16,407 MedQuAD answers")
    hits = bot.retriever.search(message, top_k=3)
    time.sleep(max(0.0, min_step - (time.time() - start)))
    if not hits or hits[0]["score"] < bot.min_score:
        result = {"answer": None, "sources": hits}
        yield (
            '<span class="mq-declined">I could not find this in the MedQuAD data, so I will not guess. '
            "Try asking about symptoms, causes, treatment or tests for a named condition.</span>\n"
            + _footer(result)
        )
        return

    start = time.time()
    yield _step("Reading the best passage with fine-tuned BERT")
    result = bot.read(message, hits)
    time.sleep(max(0.0, min_step - (time.time() - start)))

    answer = _escape(result["answer"])
    if not result.get("from_model", True):
        answer = "The model found no short answer, so here is the source passage:\n\n" + answer
    words = answer.split(" ")
    typing = ' <span class="mq-typing"><i></i><i></i><i></i></span>'
    for i in range(3, len(words), 3):
        yield " ".join(words[:i]) + typing
        time.sleep(delay)
    yield answer + "\n" + _footer(result)


def _supports(func, name: str) -> bool:
    return name in inspect.signature(func).parameters


def build_demo(bot: MedicalChatbot):
    """Build the Gradio app. Returns (demo, launch_kwargs) for demo.launch(**launch_kwargs)."""
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="sky",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )

    # Gradio 6 takes theme and css in launch(); Gradio 4 and 5 take them in Blocks().
    style = {"theme": theme, "css": CSS}
    in_launch = _supports(gr.Blocks.launch, "css")
    blocks_kwargs = {"title": "Medical Q&A chatbot"}
    if not in_launch:
        blocks_kwargs.update(style)

    chatbot_kwargs = {"height": 560, "layout": "bubble", "show_label": False}
    chat_kwargs = {}
    if _supports(gr.Chatbot.__init__, "type"):
        chatbot_kwargs["type"] = "messages"
        chat_kwargs["type"] = "messages"

    def respond(message, history):
        yield from stream_reply(bot, message)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.ChatInterface(
            fn=respond,
            chatbot=gr.Chatbot(**chatbot_kwargs),
            textbox=gr.Textbox(placeholder="Ask a health question", scale=7),
            **chat_kwargs,
        )

    return demo, (style if in_launch else {})
