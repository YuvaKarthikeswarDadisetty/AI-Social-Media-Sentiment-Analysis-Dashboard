import re
import pandas as pd
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))


def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'(.)\1+', r'\1\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()
    words = [w for w in words if w not in stop_words]

    return " ".join(words)


def preprocess_dataset():
    df = pd.read_csv("data/final_dataset.csv")

    print("🔹 Original shape:", df.shape)

    # 🔥 REMOVE NEUTRAL
    df = df[df['sentiment'] != 'neutral']

    print("🔹 After removing neutral:", df.shape)

    # Clean text
    df['clean_text'] = df['text'].apply(clean_text)

    # Remove empty
    df = df.dropna(subset=['clean_text'])
    df = df[df['clean_text'].str.strip() != ""]

    print("🔹 After cleaning:", df.shape)

    df.to_csv("data/processed_dataset.csv", index=False)

    print("✅ Preprocessing completed!")


if __name__ == "__main__":
    preprocess_dataset()