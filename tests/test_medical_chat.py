"""Tests for the chat demo (uses a stand-in model, no weights needed)."""
import pandas as pd
import pytest

from src.demo import DISCLAIMER, MedicalChatbot, PassageRetriever


@pytest.fixture
def kb():
    return pd.DataFrame({
        "qtype": ["symptoms", "treatment", "causes"],
        "Question": [
            "What are the symptoms of Glaucoma ?",
            "What are the treatments for Asthma ?",
            "What causes Anemia ?",
        ],
        "Answer": [
            "Glaucoma often has no early symptoms. Later, side vision is lost.",
            "Asthma is treated with long-term control and quick-relief medicines.",
            "Anemia can be caused by blood loss or low iron.",
        ],
    })


class FirstSentenceModel:
    """Stand-in for QuestionAnsweringModel.predict: returns the first sentence."""

    def predict(self, to_predict):
        ctx = to_predict[0]["context"]
        first = ctx.split(".")[0] + "."
        return [{"id": "0", "answer": [first]}], [{"id": "0", "probability": [0.9]}]


def test_retriever_finds_matching_question(kb):
    hits = PassageRetriever(kb).search("how is asthma treated", top_k=2)
    assert hits[0]["qtype"] == "treatment"


def test_chatbot_answers_with_source_and_disclaimer(kb):
    bot = MedicalChatbot(FirstSentenceModel(), PassageRetriever(kb))
    result = bot.ask("What are the symptoms of glaucoma?")
    assert result["answer"] == "Glaucoma often has no early symptoms."
    reply = bot.format_reply(result)
    assert "MedQuAD" in reply and DISCLAIMER in reply


def test_chatbot_declines_when_nothing_matches(kb):
    bot = MedicalChatbot(FirstSentenceModel(), PassageRetriever(kb))
    result = bot.ask("best pizza in town")
    assert result["answer"] is None
    assert "will not guess" in bot.format_reply(result)


def test_stream_reply_shows_steps_then_full_reply(kb):
    from src.demo.app import stream_reply

    bot = MedicalChatbot(FirstSentenceModel(), PassageRetriever(kb))
    frames = list(stream_reply(bot, "What are the symptoms of glaucoma?", delay=0, min_step=0))
    assert "Searching" in frames[0] and "Reading" in frames[1]
    assert frames[-1].startswith("Glaucoma often has no early symptoms.")
    assert "MedQuAD" in frames[-1] and DISCLAIMER in frames[-1]

    declined = list(stream_reply(bot, "best pizza in town", delay=0, min_step=0))
    assert "will not guess" in declined[-1]
