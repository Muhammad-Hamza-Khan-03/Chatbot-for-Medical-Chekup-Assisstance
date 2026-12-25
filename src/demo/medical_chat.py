"""Chat demo for the fine-tuned question answering model.

The training pipeline hands the model the correct passage, so on its own it
cannot answer a free question. This demo adds the missing retrieval step:
TF-IDF finds the closest MedQuAD questions, and the fine-tuned model picks the
answer span from the best matching passage. The source is always shown.
"""
import logging
from typing import Any, Dict, List, Optional

import re

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "For learning and demo use only. This is a university research project, "
    "not a medical tool, and it does not give medical advice. "
    "Please talk to a doctor about your own health."
)


# Words in a question that point to a MedQuAD question type.
QTYPE_HINTS = {
    "symptoms": ("symptom", "sign", "feel"),
    "treatment": ("treat", "cure", "therapi", "medic", "manag"),
    "causes": ("caus", "why"),
    "susceptibility": ("risk", "who get", "who is"),
    "prevention": ("prevent", "avoid", "lower my risk"),
    "exams and tests": ("diagnos", "test", "exam"),
    "inheritance": ("inherit", "genet", "run in famili"),
    "outlook": ("outlook", "prognosi", "surviv"),
    "complications": ("complic",),
}

_stemmer = PorterStemmer()
_KEEP = {"how", "who", "why"}
_STOP = ENGLISH_STOP_WORDS - _KEEP


def _tokens(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [_stemmer.stem(w) for w in words if w not in _STOP]


def guess_qtype(question: str) -> Optional[str]:
    """Guess the question type from stemmed words, e.g. 'treated' -> treatment."""
    text = " ".join(_tokens(question)) + " " + str(question).lower()
    for qtype, hints in QTYPE_HINTS.items():
        if any(h in text for h in hints):
            return qtype
    return None


class PassageRetriever:
    """Find MedQuAD passages whose question is closest to the user's question."""

    def __init__(
        self,
        df: pd.DataFrame,
        question_col: str = "Question",
        answer_col: str = "Answer",
        type_col: str = "qtype",
    ):
        self.df = df.reset_index(drop=True)
        self.question_col = question_col
        self.answer_col = answer_col
        self.type_col = type_col
        self.vectorizer = TfidfVectorizer(
            analyzer=lambda text: (lambda t: t + [" ".join(p) for p in zip(t, t[1:])])(_tokens(text)),
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(
            self.df[question_col].fillna("").astype(str)
        )
        logger.info(f"Indexed {len(self.df)} passages for retrieval")

    def search(self, query: str, top_k: int = 3, type_boost: float = 0.25) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        ranking = scores
        wanted = guess_qtype(query)
        if wanted and self.type_col in self.df:
            # Rank passages of the asked-for type higher, only where the topic already matches.
            ranking = scores + type_boost * ((self.df[self.type_col] == wanted).to_numpy() & (scores > 0.3))
        best = ranking.argsort()[::-1][:top_k]
        return [
            {
                "question": self.df.at[i, self.question_col],
                "answer": self.df.at[i, self.answer_col],
                "qtype": self.df.at[i, self.type_col] if self.type_col in self.df else None,
                "score": float(scores[i]),
            }
            for i in best
            if scores[i] > 0
        ]


class MedicalChatbot:
    """Retrieve a passage, then let the question answering model extract the answer."""

    def __init__(self, qa_model, retriever: PassageRetriever, min_score: float = 0.45):
        self.qa_model = qa_model
        self.retriever = retriever
        self.min_score = min_score

    def ask(self, question: str) -> Dict[str, Any]:
        hits = self.retriever.search(question, top_k=3)
        if not hits or hits[0]["score"] < self.min_score:
            return {"answer": None, "sources": hits}

        return self.read(question, hits)

    def read(self, question: str, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Let the fine-tuned model pick the answer from the best passage in hits."""
        best = hits[0]
        to_predict = [{"context": best["answer"], "qas": [{"question": question, "id": "0"}]}]
        answers, probabilities = self.qa_model.predict(to_predict)
        candidates = [a for a in answers[0]["answer"] if a and a.strip() and a != "empty"]
        answer: Optional[str] = candidates[0] if candidates else None
        probability = None
        if probabilities and probabilities[0]["probability"]:
            probability = float(probabilities[0]["probability"][0])
        return {
            # If the model finds no span, show the source passage and say so.
            "answer": answer or best["answer"],
            "from_model": answer is not None,
            "probability": probability,
            "sources": hits,
        }

    @staticmethod
    def format_reply(result: Dict[str, Any]) -> str:
        if not result.get("answer"):
            return (
                "I could not find this in the MedQuAD data, so I will not guess. "
                "Try asking about symptoms, causes, treatment or tests for a named condition."
                f"\n\n*{DISCLAIMER}*"
            )
        source = result["sources"][0]
        lines = [
            result["answer"]
            if result.get("from_model", True)
            else "The model found no short answer, so here is the source passage:\n\n" + result["answer"],
            "",
            f"**Source:** MedQuAD (NIH), \"{source['question']}\""
            + (f" · type: {source['qtype']}" if source.get("qtype") else "")
            + f" · match {source['score']:.2f}",
            "",
            f"*{DISCLAIMER}*",
        ]
        return "\n".join(lines)
