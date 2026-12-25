"""Core sentiment and emotion analysis utilities."""
import re
from collections import Counter
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

VADER = SentimentIntensityAnalyzer()

# Transparent, beginner-friendly emotion keyword lexicon.
EMOTION_LEXICON = {
    "joy": {"happy","love","excellent","amazing","wonderful","fantastic","great","hopeful","inspiring","delighted","glad","thankful","perfect","promising"},
    "anger": {"angry","furious","annoyed","outraged","hate","unhelpful","failure","criticised","complaints"},
    "sadness": {"sad","heartbreaking","disappointed","disappointing","poor","awful","terrible","frustrating","damage","disruption"},
    "fear": {"afraid","fear","worried","worrying","unsafe","risk","threat","concerned"},
    "surprise": {"surprised","unexpected","wow","astonishing","exceeded"},
    "trust": {"reliable","helpful","support","safe","quality","resolved","thank","improvements"},
}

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
    counts = {emotion: sum(token in words for token in tokens)
              for emotion, words in EMOTION_LEXICON.items()}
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
