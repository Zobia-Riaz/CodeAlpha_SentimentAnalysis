import pandas as pd
import pytest

from src.analyzer import analyze_dataframe, analyze_text, detect_emotion


@pytest.mark.parametrize("text,label", [("I love this, it is excellent!", "Positive"),
                                        ("This is terrible and I hate it.", "Negative"),
                                        ("The meeting is on Monday.", "Neutral")])
def test_labels(text, label):
    assert analyze_text(text)["sentiment"] == label


def test_emotions_and_negation():
    assert detect_emotion("I am so scared and worried") == "fear"
    assert detect_emotion("I am not happy") == "no clear emotion"


def test_handles_and_links_removed():
    assert analyze_text("@someone see https://example.com now")["clean_text"] == "see now"


def test_missing_columns():
    with pytest.raises(ValueError):
        analyze_dataframe(pd.DataFrame({"text": ["hi"]}))
