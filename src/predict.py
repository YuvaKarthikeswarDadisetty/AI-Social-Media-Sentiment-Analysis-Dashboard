import pickle
import numpy as np
from src.preprocess import clean_text

# Load model and vectorizer
model = pickle.load(open("models/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))


def predict_sentiment(text):
    # Clean text
    cleaned = clean_text(text)

    # Handle empty input
    if cleaned.strip() == "":
        return "neutral"

    # Vectorize
    vector = vectorizer.transform([cleaned])

    # 🔥 Get prediction probabilities
    probs = model.predict_proba(vector)[0]

    max_prob = np.max(probs)

    # 🔥 Neutral threshold logic
    if max_prob < 0.6:
        return "neutral"

    return model.classes_[np.argmax(probs)]


# Manual testing
if __name__ == "__main__":
    while True:
        user_input = input("\nEnter text (or type 'exit'): ")

        if user_input.lower() == "exit":
            break

        result = predict_sentiment(user_input)
        print("👉 Sentiment:", result)