import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.express as px
from src.preprocess import clean_text

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="AI Sentiment Dashboard", layout="wide")

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

.big-title {
    font-size: 42px;
    font-weight: bold;
}

.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 0 20px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
model = pickle.load(open("models/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

# ------------------ TITLE ------------------
st.markdown('<div class="big-title">🚀 AI Sentiment Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown("### Real-Time Social Media Emotion Analytics")

# ------------------ LOAD DATA ------------------
df = pd.read_csv("data/processed_dataset.csv")

# ------------------ KPI CARDS ------------------
col1, col2, col3 = st.columns(3)

total = len(df)
pos = (df['sentiment'] == 'positive').sum()
neg = (df['sentiment'] == 'negative').sum()

col1.metric("📊 Total Posts", total)
col2.metric("😊 Positive", f"{(pos/total)*100:.1f}%")
col3.metric("😡 Negative", f"{(neg/total)*100:.1f}%")

# ------------------ PREDICTION ------------------
st.subheader("🧠 Live Sentiment Prediction")

def predict_sentiment(text):
    cleaned = clean_text(text)

    if cleaned.strip() == "":
        return "neutral", 0

    vector = vectorizer.transform([cleaned])
    probs = model.predict_proba(vector)[0]

    confidence = np.max(probs)
    label = model.classes_[np.argmax(probs)]

    if confidence < 0.6:
        return "neutral", confidence

    return label, confidence

user_input = st.text_area("Enter text...")

if st.button("Analyze"):
    sentiment, conf = predict_sentiment(user_input)

    if sentiment == "positive":
        st.success(f"😊 Positive ({conf:.2f})")
    elif sentiment == "negative":
        st.error(f"😡 Negative ({conf:.2f})")
    else:
        st.warning(f"😐 Neutral ({conf:.2f})")

# ------------------ CHARTS ------------------

st.subheader("📊 Sentiment Analytics")

col1, col2 = st.columns(2)

sentiment_counts = df['sentiment'].value_counts()

# PIE CHART
fig1 = px.pie(
    values=sentiment_counts.values,
    names=sentiment_counts.index,
    title="Sentiment Distribution",
    color_discrete_sequence=px.colors.sequential.Viridis
)
fig1.update_layout(template="plotly_dark")  # 🔥 DARK THEME

col1.plotly_chart(fig1, use_container_width=True)

# BAR CHART
fig2 = px.bar(
    x=sentiment_counts.index,
    y=sentiment_counts.values,
    title="Sentiment Count",
    color=sentiment_counts.index
)
fig2.update_layout(template="plotly_dark")  # 🔥 DARK THEME

col2.plotly_chart(fig2, use_container_width=True)

# ------------------ TREND ------------------

st.subheader("📈 Sentiment Trend")

df['index'] = range(len(df))
df['numeric'] = df['sentiment'].map({'positive': 1, 'negative': -1})

fig3 = px.line(
    df.head(300),
    x='index',
    y='numeric',
    title="Trend Over Time"
)
fig3.update_layout(template="plotly_dark")  # 🔥 DARK THEME

st.plotly_chart(fig3, use_container_width=True)

# ------------------ AI INSIGHTS ------------------

st.subheader("🤖 AI Insights")

if pos > neg:
    st.success("Users are generally satisfied. Product sentiment is strong.")
else:
    st.error("Users show dissatisfaction. Improvements needed.")

# ------------------ DATA ------------------

st.subheader("📄 Dataset Preview")
st.dataframe(df.head(10))

# ------------------ FOOTER ------------------

st.markdown("---")
st.markdown("✨ Built with NLP, Machine Learning & Streamlit")