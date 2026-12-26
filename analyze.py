"""Run the full analysis: results CSV, charts, evaluation and insights report.

    python analyze.py                        # real Amazon, social media and news text
    python analyze.py --input my_file.csv    # your CSV with `text` and `source` columns
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import STOPWORDS, WordCloud

from src.analyzer import analyze_dataframe

ROOT = Path(__file__).parent
ORDER = ["Positive", "Neutral", "Negative"]
COLORS = ["#16a34a", "#94a3b8", "#dc2626"]
ASPECTS = {"picture/screen": "picture|screen|display|image|photo", "sound": "sound|audio|speaker",
           "battery": "battery|batteries|charge", "price/value": "price|value|money|cheap|expensive",
           "ease of use": "easy|difficult|setup|install|instructions", "software": "software|program|menu",
           "service/support": "service|support|warranty", "build quality": "quality|build|broke|sturdy|durable"}
NEUTRAL_BAND = 0.5  # human ratings run from -4 to +4


def save(images, name):
    plt.tight_layout()
    plt.savefig(images / name, dpi=150, bbox_inches="tight")
    plt.close()


def title(text):
    plt.title(text, loc="left", fontweight="bold")


def charts(data, images):
    images.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    share = pd.crosstab(data.source, data.sentiment, normalize="index").reindex(columns=ORDER, fill_value=0) * 100
    ax = share.plot.barh(stacked=True, color=COLORS, figsize=(10, 3.8), width=.65)
    for bars in ax.containers:
        ax.bar_label(bars, labels=[f"{v:.0f}%" if v >= 6 else "" for v in bars.datavalues],
                     label_type="center", color="white", fontweight="bold")
    title("Sentiment by source (%)")
    plt.ylabel("")
    plt.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, -.1), frameon=False)
    save(images, "01_sentiment_by_source.png")

    emo = data[data.emotion != "no clear emotion"]
    if len(emo):
        table = pd.crosstab(emo.emotion, emo.source, normalize="columns") * 100
        table.plot.bar(figsize=(10, 4.2), color=["#257de0", "#f47230", "#00b894"], rot=0)
        title("Emotions among texts with an emotion word (%)")
        plt.xlabel("")
        plt.legend(frameon=False, title="")
        save(images, "02_emotions.png")

    names = sorted(data.source.unique())
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        ax.hist(data.compound[data.source == name], bins=21, range=(-1, 1), color="#257de0")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xlabel("VADER compound score")
    save(images, "03_score_distribution.png")


def amazon_insights(data, images):
    """Aspect sentiment and word clouds for product reviews."""
    reviews = data[data.source.str.contains("Amazon")]
    if reviews.empty:
        return None
    rows = []
    for aspect, pattern in ASPECTS.items():
        hit = reviews[reviews.clean_text.str.contains(rf"\b(?:{pattern})", case=False, regex=True)]
        if len(hit) >= 5:
            rows.append((aspect, len(hit), (hit.sentiment == "Positive").mean() * 100,
                         (hit.sentiment == "Negative").mean() * 100))
    table = pd.DataFrame(rows, columns=["aspect", "mentions", "positive_%", "negative_%"]).sort_values("negative_%")
    if len(table):
        plt.figure(figsize=(9, 4.5))
        plt.barh(table.aspect, table["negative_%"], color="#dc2626")
        for i, (v, n) in enumerate(zip(table["negative_%"], table.mentions)):
            plt.text(v + .4, i, f"{v:.0f}%  ({n} mentions)", va="center", fontsize=9)
        plt.xlim(0, table["negative_%"].max() * 1.35)
        title("Share of negative text by product aspect (Amazon)")
        save(images, "04_product_aspects.png")
    stop = STOPWORDS | {"one", "will", "s", "t", "even", "really", "much", "thing", "use", "used"}
    for label, cmap, name in [("Positive", "Greens", "05_wordcloud_positive.png"),
                              ("Negative", "Reds", "06_wordcloud_negative.png")]:
        text = " ".join(reviews.clean_text[reviews.sentiment == label]).lower()
        if re.search("[a-z]{3}", text):
            WordCloud(width=1200, height=600, background_color="white", colormap=cmap, stopwords=stop,
                      max_words=80, random_state=1, collocations=False).generate(text).to_file(images / name)
    return table.sort_values("negative_%", ascending=False)


def evaluate(data, images):
    """Compare VADER with human ratings, when the data has them."""
    truth = np.select([data.human_score >= NEUTRAL_BAND, data.human_score <= -NEUTRAL_BAND],
                      ["Positive", "Negative"], "Neutral")
    matrix = pd.crosstab(pd.Series(truth, name="human"), data.sentiment.rename("model").reset_index(drop=True))
    matrix = matrix.reindex(index=ORDER, columns=ORDER, fill_value=0)
    tp = np.diag(matrix)
    precision = tp / matrix.sum(axis=0).replace(0, np.nan).values
    recall = tp / matrix.sum(axis=1).replace(0, np.nan).values
    f1 = 2 * precision * recall / (precision + recall)
    per_source = pd.DataFrame({
        source: {"texts": len(g), "accuracy_%": (truth[data.source.values == source] == g.sentiment).mean() * 100,
                 "correlation": g.compound.corr(g.human_score)}
        for source, g in data.groupby("source")}).T
    plt.figure(figsize=(5.5, 4.5))
    values = matrix.div(matrix.sum(axis=1), axis=0).values * 100
    plt.imshow(values, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            plt.text(j, i, f"{values[i, j]:.0f}%", ha="center", va="center",
                     color="white" if values[i, j] > 55 else "black")
    plt.xticks(range(3), ORDER)
    plt.yticks(range(3), ORDER)
    plt.xlabel("VADER label")
    plt.ylabel("Human label")
    title("VADER against human ratings")
    save(images, "07_confusion_matrix.png")
    return {"accuracy": tp.sum() / matrix.values.sum() * 100, "macro_f1": np.nanmean(f1),
            "per_source": per_source}


def md_table(frame):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    return "\n".join([head] + ["| " + " | ".join(map(str, r)) + " |" for r in frame.itertuples(index=False)])


def report(data, aspects, scores, path):
    share = (pd.crosstab(data.source, data.sentiment, normalize="index")
             .reindex(columns=ORDER, fill_value=0) * 100).round(1).reset_index()
    text = [f"# Sentiment insights\n\n{len(data):,} texts analysed.\n\n## Public opinion by source (%)\n",
            md_table(share),
            f"\nTexts with no emotion keyword: {(data.emotion == 'no clear emotion').mean():.0%}."]
    if aspects is not None and len(aspects):
        worst = aspects.iloc[0]
        best = aspects.loc[aspects["positive_%"].idxmax()]
        text += ["\n## Product aspects in Amazon text\n", md_table(aspects.round(1)),
                 f"\n**Product development:** review complaints about *{worst.aspect}* first "
                 f"({worst['negative_%']:.0f}% of its mentions are negative).",
                 f"\n**Marketing:** *{best.aspect}* has the highest positive share ({best['positive_%']:.0f}%); "
                 "check those comments for messages worth using."]
    if scores:
        text += [f"\n## How reliable is this?\n\nAccuracy against human ratings: **{scores['accuracy']:.1f}%**, "
                 f"macro F1: **{scores['macro_f1']:.2f}**.\n",
                 md_table(scores["per_source"].round(2).rename_axis("source").reset_index()),
                 f"\nHuman neutral means a mean rating between -{NEUTRAL_BAND} and +{NEUTRAL_BAND}. "
                 "VADER's authors developed and tested it on these datasets, so expect lower accuracy on new data."]
    text.append("\n## Limits\n\nThese are old research samples without dates, so they show patterns across sources, "
                "not current opinion or trends over time. Aspect and emotion matching use keywords and miss context.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=ROOT / "data" / "real_texts.csv")
    parser.add_argument("--outdir", default=ROOT, type=Path)
    args = parser.parse_args()
    data = analyze_dataframe(pd.read_csv(args.input))
    out = args.outdir
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "outputs" / "analyzed_results.csv", index=False)
    images = out / "images"
    charts(data, images)
    aspects = amazon_insights(data, images)
    scores = evaluate(data, images) if "human_score" in data else None
    report(data, aspects, scores, out / "reports" / "insights.md")
    print(data.sentiment.value_counts().to_string())
    print(f"Done. See {out / 'reports' / 'insights.md'}")


if __name__ == "__main__":
    main()
