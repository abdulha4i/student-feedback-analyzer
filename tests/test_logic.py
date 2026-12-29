import pytest

from logic import (MAX_CHARS, FeedbackAnalyzer, InputError, ModelError,
                   validate_text)

LONG = "The course was helpful and clear. " * 10


def fake(output):
    return lambda task, model: lambda text, **kw: [output]


@pytest.mark.parametrize("bad", [None, "", "   ", "a", "x" * (MAX_CHARS + 1),
                                 "12345 !!!", "یہ کورس اچھا تھا"])
def test_invalid_input_rejected(bad):
    with pytest.raises(InputError):
        validate_text(bad)


def test_text_is_stripped():
    assert validate_text("  good class  ") == "good class"


def test_max_length_accepted():
    assert len(validate_text("a" * MAX_CHARS)) == MAX_CHARS


@pytest.mark.parametrize("label,score,expected", [
    ("POSITIVE", 0.99, "Positive"),
    ("NEGATIVE", 0.90, "Negative"),
    ("POSITIVE", 0.60, "Neutral"),
])
def test_sentiment_labels(label, score, expected):
    analyzer = FeedbackAnalyzer(fake({"label": label, "score": score}))
    assert analyzer.sentiment("Great lab").label == expected


def test_short_text_skips_model():
    def loader(task, model):
        raise AssertionError("model should not load")

    assert FeedbackAnalyzer(loader).summarize("Good lab") == "Good lab"


def test_long_text_is_summarized():
    analyzer = FeedbackAnalyzer(fake({"summary_text": " Helpful course. "}))
    assert analyzer.summarize(LONG) == "Helpful course."


def test_load_failure_becomes_model_error():
    def loader(task, model):
        raise OSError("offline")

    with pytest.raises(ModelError):
        FeedbackAnalyzer(loader).sentiment("Great lab")


def test_model_is_loaded_once():
    calls = []

    def loader(task, model):
        calls.append(task)
        return fake({"label": "POSITIVE", "score": 0.9})(task, model)

    analyzer = FeedbackAnalyzer(loader)
    analyzer.sentiment("Great lab")
    analyzer.sentiment("Great lab")
    assert len(calls) == 1
