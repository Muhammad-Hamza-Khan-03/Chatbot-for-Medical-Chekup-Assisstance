"""Gradio chat app for the medical Q&A demo, with loaders and light animation.

Each reply shows the real steps as they happen: searching MedQuAD, reading the
best passage with the fine-tuned model, then the answer streams in with its
source and the medical disclaimer in their own boxes.
"""
import inspect
import time
from typing import Iterator, List, Optional

from .medical_chat import DISCLAIMER, MedicalChatbot

DEFAULT_EXAMPLES = [
    "Who is at risk for shingles?",
    "How is high blood pressure treated?",
    "What are the symptoms of asthma?",
    "What causes iron deficiency anemia?",
]

CSS = """
.gradio-container {max-width: 980px !important; margin: 0 auto !important;}
#mq-hero {
  position: relative; overflow: hidden; border-radius: 18px; padding: 20px 26px 18px;
  background: linear-gradient(120deg, #0f766e, #0e7490 55%, #1d4ed8);
  background-size: 200% 200%; animation: mqGradient 12s ease infinite; color: #fff;
}
#mq-hero h1 {margin: 0 0 6px; font-size: 1.65rem; font-weight: 700; color: #fff; letter-spacing: -0.01em;}
#mq-hero p {margin: 0; opacity: .92; font-size: .98rem; color: #fff;}
#mq-hero .mq-status, #mq-hero .mq-chip {color: #fff !important;}
.mq-status {display: inline-flex; align-items: center; gap: 8px; margin-bottom: 12px;
  font-size: .82rem; background: rgba(255,255,255,.16); padding: 4px 11px; border-radius: 999px;}
.mq-dot {width: 8px; height: 8px; border-radius: 50%; background: #4ade80; animation: mqPulse 1.8s infinite;}
.mq-chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px;}
.mq-chip {font-size: .8rem; padding: 5px 11px; border-radius: 999px; background: rgba(255,255,255,.14);
  border: 1px solid rgba(255,255,255,.22); opacity: 0; animation: mqRise .5s ease forwards;}
.mq-chip:nth-child(2) {animation-delay: .08s} .mq-chip:nth-child(3) {animation-delay: .16s}
.mq-chip:nth-child(4) {animation-delay: .24s}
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
@keyframes mqGradient {0% {background-position: 0% 50%} 50% {background-position: 100% 50%} 100% {background-position: 0% 50%}}
@keyframes mqPulse {0% {box-shadow: 0 0 0 0 rgba(74,222,128,.7)} 70% {box-shadow: 0 0 0 8px rgba(74,222,128,0)} 100% {box-shadow: 0 0 0 0 rgba(74,222,128,0)}}
@keyframes mqRise {from {opacity: 0; transform: translateY(8px)} to {opacity: 1; transform: none}}
@keyframes mqSpin {to {transform: rotate(360deg)}}
@keyframes mqBounce {0%, 80%, 100% {transform: scale(.6); opacity: .5} 40% {transform: scale(1); opacity: 1}}
"""

HERO_HTML = """
<div id="mq-hero">
  <div class="mq-status"><span class="mq-dot"></span>Model loaded</div>
  <h1>Medical Q&amp;A chatbot</h1>
  <p>Ask a health question. The bot finds the closest NIH answer in MedQuAD and a fine-tuned BERT model reads it for you.</p>
  <div class="mq-chips">
    <span class="mq-chip">16,407 NIH question and answer pairs</span>
    <span class="mq-chip">Fine-tuned BERT</span>
    <span class="mq-chip">Search, then read</span>
    <span class="mq-chip">Source on every answer</span>
  </div>
</div>
"""

PLACEHOLDER = (
    "<div style='text-align:center;color:#64748b'>"
    "<div style='font-size:2rem'>🩺</div>"
    "<b>Ask about symptoms, causes, treatment or tests</b><br>"
    "Pick an example below or type your own question.</div>"
)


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


def build_demo(bot: MedicalChatbot, examples: Optional[List[str]] = None):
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

    chatbot_kwargs = {"height": 430, "placeholder": PLACEHOLDER, "layout": "bubble"}
    chat_kwargs = {}
    if _supports(gr.Chatbot.__init__, "type"):
        chatbot_kwargs["type"] = "messages"
        chat_kwargs["type"] = "messages"

    def respond(message, history):
        yield from stream_reply(bot, message)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(HERO_HTML)
        gr.ChatInterface(
            fn=respond,
            chatbot=gr.Chatbot(**chatbot_kwargs),
            textbox=gr.Textbox(placeholder="Ask a health question, e.g. How is asthma diagnosed?", scale=7),
            examples=examples or DEFAULT_EXAMPLES,
            **chat_kwargs,
        )

    return demo, (style if in_launch else {})
