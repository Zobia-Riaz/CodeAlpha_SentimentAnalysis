"""Rebuild data/real_texts.csv from the human-rated datasets published with VADER.

Download https://github.com/cjhutto/vaderSentiment/raw/master/additional_resources/hutto_ICWSM_2014.tar.gz,
extract it, then run:  python -m src.prepare_data path/to/hutto_ICWSM_2014
"""
import sys
from pathlib import Path

import pandas as pd

from .analyzer import clean_text

FILES = {"Amazon reviews": "amazonReviewSnippets", "Social media": "tweets", "News": "nytEditorialSnippets"}


def build(folder: Path) -> pd.DataFrame:
    frames = []
    for source, stem in FILES.items():
        rows = [line.split("\t", 2) for line in
                (folder / f"{stem}_GroundTruth.txt").read_text(encoding="utf-8", errors="replace").splitlines()]
        frame = pd.DataFrame(rows, columns=["id", "human_score", "text"])
        frame.insert(1, "source", source)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["human_score"] = data["human_score"].astype(float).round(3)
    data["text"] = data["text"].map(clean_text)  # also removes @handles
    return data[data["text"] != ""][["id", "source", "text", "human_score"]]


if __name__ == "__main__":
    build(Path(sys.argv[1])).to_csv("data/real_texts.csv", index=False)
