"""SCD logic for the student feedback analyzer. No UI code here."""
import logging
from dataclasses import dataclass

MIN_CHARS = 3
MAX_CHARS = 3000
SUMMARY_MIN_WORDS = 40
NEUTRAL_BELOW = 0.75
SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SUMMARY_MODEL = "google-t5/t5-small"

logger = logging.getLogger(__name__)


class InputError(ValueError):
    """The user's text cannot be processed."""


class ModelError(RuntimeError):
    """A model failed to load or to run."""


@dataclass(frozen=True)
class Sentiment:
    label: str
    score: float


def validate_text(text):
    """Pre: any value. Post: returns stripped English text of
    MIN_CHARS..MAX_CHARS characters, else raises InputError."""
    if not isinstance(text, str) or not text.strip():
        raise InputError("Please enter some text.")
    text = text.strip()
    if len(text) < MIN_CHARS:
        raise InputError("Text is too short.")
    if len(text) > MAX_CHARS:
        raise InputError(f"Text is longer than {MAX_CHARS} characters.")
    letters = [c for c in text if c.isalpha()]
    # Heuristic: rejects non-Latin scripts, not other Latin-script languages.
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
        raise InputError("Only English text is supported.")
    return text


def load_pipeline(task, model):
    """Pre: task and model are valid. Post: returns a pipeline."""
    from transformers import pipeline  # lazy: tests need no model library

    return pipeline(task, model=model)


class FeedbackAnalyzer:
    """Sentiment analysis and summarization with injectable models."""

    def __init__(self, loader=load_pipeline):
        self._loader = loader
        self._cache = {}

    def _run(self, task, model, text, **options):
        try:
            if task not in self._cache:
                self._cache[task] = self._loader(task, model)
            return self._cache[task](text, truncation=True, **options)[0]
        except Exception as exc:
            logger.exception("%s failed", task)
            raise ModelError("The model is unavailable. Try again.") from exc

    def sentiment(self, text):
        """Pre: valid text (see validate_text). Post: label is Positive,
        Negative or Neutral (low confidence) and 0 <= score <= 1."""
        result = self._run("sentiment-analysis", SENTIMENT_MODEL,
                           validate_text(text))
        score = float(result["score"])
        label = result["label"].title()
        if score < NEUTRAL_BELOW:
            label = "Neutral"
        return Sentiment(label, score)

    def summarize(self, text):
        """Pre: valid text. Post: returns a non-empty summary; text under
        SUMMARY_MIN_WORDS words is returned unchanged."""
        text = validate_text(text)
        words = len(text.split())
        if words < SUMMARY_MIN_WORDS:
            return text
        result = self._run("summarization", SUMMARY_MODEL, text,
                           max_length=min(130, words), min_length=10,
                           do_sample=False)
        return result["summary_text"].strip()
