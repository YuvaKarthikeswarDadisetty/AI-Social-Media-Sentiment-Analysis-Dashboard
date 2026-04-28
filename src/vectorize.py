import pandas as pd
import pickle
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer


def vectorize_text():
    df = pd.read_csv("data/processed_dataset.csv")

    print("🔹 Loaded Data:", df.shape)

    df = df.dropna(subset=['clean_text'])
    df = df[df['clean_text'].str.strip() != ""]

    X = df['clean_text']
    y = df['sentiment']

    # 🔥 STRONG TF-IDF (KEY CHANGE)
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),   # BIG UPGRADE
        min_df=2,
        max_df=0.95,
        stop_words='english',
        sublinear_tf=True
    )

    X_vectors = vectorizer.fit_transform(X)

    print("🔹 TF-IDF Shape:", X_vectors.shape)

    pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))
    scipy.sparse.save_npz("data/X_vectors.npz", X_vectors)
    y.to_csv("data/y_labels.csv", index=False)

    print("✅ Vectorization completed!")


if __name__ == "__main__":
    vectorize_text()