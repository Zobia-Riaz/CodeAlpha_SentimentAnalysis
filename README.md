<div align="center">

# 📊 SentimentScope: Sentiment and Emotion Analysis

**CodeAlpha Data Analytics Internship · Sentiment Analysis task**

![Python](https://img.shields.io/badge/Python-3.10%2B-257de0) ![VADER](https://img.shields.io/badge/NLP-VADER%20lexicon-16a34a) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-dc2626) ![Texts](https://img.shields.io/badge/Texts-13%2C098-6a4ce2)

</div>

Classifies Amazon reviews, social media posts and news text as positive, neutral or negative,
detects six emotions, and turns the patterns into marketing and product suggestions.

![Dashboard](images/dashboard.png)

## ✅ Task requirements

| Requirement | Where |
|---|---|
| Classify positive, negative, neutral | `src/analyzer.py` (VADER) |
| NLP and lexicons for emotions | `src/analyzer.py` (keyword lexicon with negation handling) |
| Amazon, social media and news data | `data/real_texts.csv` |
| Opinion patterns | charts below and the dashboard |
| Marketing and product insights | [`reports/insights.md`](reports/insights.md) |

## 🔑 Key findings

| Source | Positive | Neutral | Negative |
|---|---|---|---|
| Amazon reviews | 51% | 30% | 20% |
| Social media | 65% | 6% | 29% |
| News | 36% | 36% | 28% |

- **Product development:** service/support has the largest negative share of the product aspects (33%).
- **Marketing:** ease of use has the largest positive share (73%).
- **Reliability:** 65.5% accuracy and 0.63 macro F1 against human ratings. Social media is strongest (82%), news weakest (56%).

## 🖼️ Charts

![Sentiment by source](images/01_sentiment_by_source.png)

| | |
|---|---|
| ![](images/02_emotions.png) | ![](images/04_product_aspects.png) |
| ![](images/05_wordcloud_positive.png) | ![](images/06_wordcloud_negative.png) |
| ![](images/07_confusion_matrix.png) | ![](images/03_score_distribution.png) |

## 🚀 Run it

```bash
pip install -r requirements.txt
python analyze.py        # results CSV, charts and insights report
streamlit run app.py     # interactive dashboard
python -m pytest -q      # tests
```

Your own data: `python analyze.py --input my_file.csv --outdir my_results` (columns `text` and `source`).

## 🧠 Method

1. **Cleaning:** remove links and @handles, tidy spacing.
2. **Sentiment:** VADER compound score; 0.05 or more is positive, -0.05 or less is negative.
3. **Emotion:** count keywords for joy, anger, sadness, fear, surprise and trust; skip negated words.
4. **Aspects:** group Amazon text by product keywords (battery, sound, service and so on).
5. **Evaluation:** compare with the mean human rating; between -0.5 and +0.5 counts as neutral.

## 📁 Structure

```text
├── app.py          # dashboard
├── analyze.py      # full analysis
├── src/            # analyzer and data preparation
├── data/           # real texts and a small upload demo
├── images/         # charts
├── reports/        # insights
└── tests/
```

## 📄 Data

Human-rated Amazon review snippets, tweets and New York Times editorial snippets from
[Hutto & Gilbert's VADER repository](https://github.com/cjhutto/vaderSentiment) (MIT licence).
Cite: Hutto, C.J. & Gilbert, E. (2014), ICWSM. @handles are removed in the copy here.
`data/sample_reviews.csv` is a small set of invented examples for trying the upload button.

## ⚠️ Limitations

- VADER was developed and tested on these datasets, so accuracy on new data will likely be lower.
- The samples are old and undated: they show differences between sources, not current trends.
- 82% of texts have no emotion keyword.
- Keyword methods miss sarcasm and context.

## 👩‍💻 Author

**Zobia Riaz** · [GitHub](https://github.com/Zobia-Riaz) · Code released under the MIT License.
