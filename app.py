"""Interactive Streamlit dashboard for sentiment analysis."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.analyzer import analyze_dataframe, analyze_text

ROOT = Path(__file__).parent
st.set_page_config(page_title="SentimentScope | NLP Dashboard", page_icon="📊", layout="wide")

st.markdown("""
<style>
.main-header {font-size:2.35rem;font-weight:800;letter-spacing:-1px}
.sub-header {color:#64748b;font-size:1.03rem}
div[data-testid="stMetric"] {background:rgba(120,120,120,.07);padding:14px;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📊 SentimentScope</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Explore opinions, emotions and trends across product reviews, social media and news.</div>', unsafe_allow_html=True)
st.divider()

with st.sidebar:
    st.header("⚙️ Data controls")
    st.write("Upload a CSV with **text** and **source** columns, or use the included real research dataset.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    use_demo = st.toggle("Use included dataset", value=uploaded is None)
    st.caption("Amazon, tweet and news snippets published with the VADER paper (MIT licence).")
    st.divider()
    st.markdown("**Analysis method**")
    st.write("VADER lexicon-based sentiment scoring + a transparent keyword emotion lexicon.")

if uploaded is not None and not use_demo:
    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()
else:
    raw = pd.read_csv(ROOT / "data" / "real_texts.csv")

if not {"text", "source"}.issubset(raw.columns):
    st.error("Your CSV needs at least two columns named `text` and `source`.")
    st.stop()

cached_analysis = st.cache_data(analyze_dataframe)

try:
    data = cached_analysis(raw)
except Exception as exc:
    st.error(str(exc))
    st.stop()

source_options = sorted(data["source"].dropna().astype(str).unique())
selected_sources = st.sidebar.multiselect("Filter sources", source_options, default=source_options)
filtered = data[data["source"].astype(str).isin(selected_sources)].copy()
if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

total = len(filtered)
positive = (filtered.sentiment == "Positive").sum()
negative = (filtered.sentiment == "Negative").sum()
neutral = (filtered.sentiment == "Neutral").sum()
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total records", f"{total:,}")
c2.metric("Positive", f"{positive:,}", f"{positive/total:.0%} of data")
c3.metric("Negative", f"{negative:,}", f"{negative/total:.0%} of data")
c4.metric("Neutral", f"{neutral:,}", f"{neutral/total:.0%} of data")

left,right = st.columns(2)
counts = filtered["sentiment"].value_counts().reindex(["Positive","Neutral","Negative"], fill_value=0).rename_axis("Sentiment").reset_index(name="Count")
with left:
    st.subheader("Sentiment distribution")
    fig = px.pie(counts, names="Sentiment", values="Count", hole=.48,
                 color="Sentiment", color_discrete_map={"Positive":"#16a34a","Neutral":"#64748b","Negative":"#dc2626"})
    fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), legend_title="")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Sentiment by source")
    by_source = filtered.groupby(["source","sentiment"]).size().reset_index(name="Count")
    fig = px.bar(by_source, x="source", y="Count", color="sentiment", barmode="group",
                 color_discrete_map={"Positive":"#16a34a","Neutral":"#64748b","Negative":"#dc2626"})
    fig.update_layout(xaxis_title="", yaxis_title="Records", legend_title="Sentiment")
    st.plotly_chart(fig, width="stretch")

left,right = st.columns(2)
with left:
    st.subheader("Emotion patterns")
    st.caption(f'{(filtered.emotion == "no clear emotion").mean():.0%} of texts have no emotion keyword and are not shown.')
    emotions = filtered.loc[filtered.emotion != "no clear emotion", "emotion"].value_counts().rename_axis("Emotion").reset_index(name="Count")
    fig = px.bar(emotions, x="Emotion", y="Count", color="Emotion")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Records")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Average sentiment score by source")
    avg = filtered.groupby("source", as_index=False)["compound"].mean()
    fig = px.bar(avg, x="source", y="compound", color="compound", color_continuous_scale="RdYlGn",
                 range_color=[-1,1])
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title="", yaxis_title="Mean VADER compound score")
    st.plotly_chart(fig, width="stretch")

st.subheader("🔎 Try live text analysis")
user_text = st.text_area("Enter a review, post or news headline", placeholder="Example: The service was excellent and the staff were very helpful.")
if st.button("Analyze text", type="primary", disabled=not user_text.strip()):
    result = analyze_text(user_text)
    a,b,c = st.columns(3)
    a.metric("Sentiment", result["sentiment"])
    b.metric("Emotion", result["emotion"].title())
    c.metric("Compound score", f'{result["compound"]:.3f}')
    st.caption("VADER compound score ranges from -1 (most negative) to +1 (most positive).")

st.subheader("📋 Analyzed records")
display_cols = [c for c in ["source","text","sentiment","compound","emotion"] if c in filtered.columns]
st.dataframe(filtered[display_cols], width="stretch", hide_index=True)
csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download analyzed CSV", csv, "sentiment_analysis_results.csv", "text/csv")

st.info("Interpretation note: sentiment and emotion detection are estimates. Sarcasm, slang, multilingual text and context can reduce accuracy. The emotion lexicon is intentionally simple and should be expanded and validated for production use.")
