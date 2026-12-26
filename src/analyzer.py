"""Core sentiment and emotion analysis utilities."""
import re
from collections import Counter
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

VADER = SentimentIntensityAnalyzer()

# Transparent keyword emotion lexicon (extend it for your own domain).
EMOTION_LEXICON = {
    "joy": {"happy","happiness","love","loved","loves","excellent","amazing","awesome","wonderful","fantastic","great",
            "fun","enjoy","enjoyed","delighted","glad","thankful","perfect","excited","beautiful","yay","pleased"},
    "anger": {"angry","anger","furious","annoyed","annoying","outraged","outrage","hate","hated","mad","rage",
              "frustrated","frustrating","unhelpful","complaint","complaints","ridiculous"},
    "sadness": {"sad","sadness","cry","crying","heartbreaking","disappointed","disappointing","disappointment",
                "depressed","miss","lost","loss","sorry","unhappy","grief","hurt"},
    "fear": {"afraid","fear","fears","scared","scary","worried","worry","worrying","unsafe","risk","threat",
             "concerned","danger","dangerous","nervous","panic","terror"},
    "surprise": {"surprised","surprise","surprising","unexpected","unexpectedly","wow","astonishing","shocked",
                 "shocking","exceeded","omg","unbelievable"},
    "trust": {"reliable","helpful","support","trust","trusted","safe","quality","resolved","recommend",
              "recommended","dependable","solid","honest"},
}
NEGATORS = {"not", "no", "never", "nothing", "without", "hardly", "cannot"}

def clean_text(text: str) -> str:
    """Normalize whitespace and remove URLs; retain punctuation for VADER."""
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def detect_emotion(text: str) -> str:
    """Return the emotion with the highest lexicon hit count, or 'no clear emotion'."""
    tokens = re.findall(r"[a-z']+", clean_text(text).lower())
    counts = dict.fromkeys(EMOTION_LEXICON, 0)
    for i, token in enumerate(tokens):
        # "not happy" must not count as joy.
        if any(t in NEGATORS or t.endswith("n't") for t in tokens[max(0, i - 2):i]):
            continue
        for emotion, words in EMOTION_LEXICON.items():
            counts[emotion] += token in words
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "no clear emotion"

def analyze_text(text: str) -> dict:
    cleaned = clean_text(text)
    scores = VADER.polarity_scores(cleaned)
    compound = scores["compound"]
    # Standard VADER compound thresholds.
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "clean_text": cleaned,
        "sentiment": label,
        "compound": compound,
        "positive_score": scores["pos"],
        "neutral_score": scores["neu"],
        "negative_score": scores["neg"],
        "emotion": detect_emotion(cleaned),
    }

def analyze_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    required = {"text", "source"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV must contain these columns: {', '.join(sorted(missing))}")
    result = data.copy()
    result["text"] = result["text"].fillna("").astype(str)
    analyzed = result["text"].apply(analyze_text).apply(pd.Series)
    return pd.concat([result.reset_index(drop=True), analyzed], axis=1)
