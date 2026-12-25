# 📊 Sentiment Analysis — CodeAlpha Project

**SentimentScope** is an end-to-end beginner-friendly Natural Language Processing (NLP) project that classifies text as **positive, negative or neutral**, detects basic emotions, and explores opinion patterns across product reviews, social media posts and news-style text.

> The included dataset is synthetic demonstration data created for this project. It is not scraped from Amazon, social platforms or news publishers. You can upload a properly licensed CSV of your own.

## ✨ Features

- Text cleaning and preprocessing.
- Lexicon-based sentiment classification using **VADER**.
- Positive, negative and neutral labels plus continuous compound scores.
- Keyword-lexicon emotion detection: joy, anger, sadness, fear, surprise and trust.
- Multi-source analysis: Amazon-style reviews, social-media-style posts and news-style text.
- Interactive Streamlit dashboard.
- Charts for sentiment distribution, sentiment by source, emotion patterns and average sentiment score.
- CSV upload and analyzed-results download.
- Command-line analysis script.

## 🖥️ Dashboard preview

The chart below summarizes the illustrative dataset labels (not model predictions):

![Illustrative dataset label counts](outputs/dataset_overview.png)

Run the app to see interactive Plotly charts and filters. The dashboard includes:
1. KPI cards for total, positive, negative and neutral records.
2. Sentiment distribution donut chart.
3. Grouped sentiment comparison by source.
4. Emotion frequency chart.
5. Average compound score by source.
6. Live text analyzer and downloadable results table.

## 📁 Project structure

```text
CodeAlpha_SentimentAnalysis/
├── app.py
├── analyze.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
├── data/
│   └── sample_reviews.csv
├── outputs/
│   └── .gitkeep
└── src/
    ├── __init__.py
    └── analyzer.py
```

## 🚀 Installation

Python 3.9 or newer is recommended.

```bash
git clone https://github.com/Zobia-Riaz/CodeAlpha_SentimentAnalysis.git
cd CodeAlpha_SentimentAnalysis
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the dashboard

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser.

## 🧪 Run analysis from the terminal

Use the included sample data:

```bash
python analyze.py
```

Use your own CSV:

```bash
python analyze.py --input data/my_reviews.csv --output outputs/my_results.csv
```

Your CSV must contain at least these columns:

| Column | Description |
|---|---|
| `text` | Review, post, headline or other text |
| `source` | Data source label, e.g. Amazon, Social Media, News |

Additional columns are retained in the output.

## 🧠 Methodology

### 1. Text preprocessing
The analyzer removes URLs and social media handles and normalizes whitespace. Punctuation is retained because it can contribute to VADER's scoring.

### 2. Sentiment analysis
VADER returns positive, neutral, negative and compound scores. The compound score is mapped using the commonly used thresholds:

- Compound ≥ 0.05 → **Positive**
- Compound ≤ -0.05 → **Negative**
- Otherwise → **Neutral**

### 3. Emotion detection
A small, transparent keyword lexicon counts emotion-related words and returns the category with the highest count. If no emotion keyword is found, it returns `no clear emotion`.

This is a learning-oriented baseline, not a clinically validated emotion model. A text may express multiple emotions, while this simple implementation returns only the strongest matching category.

### 4. Pattern analysis
The dashboard compares sentiment and emotion frequencies across sources and calculates the average compound score for each source.

## 📊 Dataset

`data/sample_reviews.csv` contains 52 illustrative records across three source categories:
- Amazon-style product reviews
- Social-media-style posts
- News-style text

The `demo_label` column is included only to describe the examples; model predictions are generated independently and may differ from these labels.

## 🎯 How the results can be used

- **Marketing:** identify recurring positive and negative customer themes.
- **Product development:** find common complaints and improvement opportunities.
- **Social insights:** monitor public discussion patterns.
- **News analysis:** explore the tone of a collection of headlines or articles.

Do not make high-impact decisions from this baseline alone. Validate on representative, labelled data and review errors before using results operationally.

## ⚠️ Limitations and future improvements

- VADER is primarily designed for English social-media-style text.
- Sarcasm, irony, mixed sentiment, domain-specific language and multilingual text are challenging.
- The emotion detector is a basic keyword lexicon and does not understand context.
- The demo data is synthetic and cannot support claims about real public opinion.
- For stronger evaluation, add a manually labelled test set and report accuracy, precision, recall, F1-score and a confusion matrix.
- Future extensions: multilingual models, transformer-based classification, topic modelling, time-series analysis and verified API-based data collection that respects platform terms and privacy.

## 📚 References

- Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* Proceedings of ICWSM.
- VADER Sentiment: https://github.com/cjhutto/vaderSentiment
- Streamlit documentation: https://docs.streamlit.io/
- Plotly Python documentation: https://plotly.com/python/

## 👩‍💻 Author

**Zobia Riaz**  
GitHub: https://github.com/Zobia-Riaz

## 📄 License

This project is released under the MIT License. See `LICENSE`.
