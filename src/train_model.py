import pandas as pd
import pickle
import scipy.sparse
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt


def save_classification_report_image(report_dict):
    df = pd.DataFrame(report_dict).transpose()

    os.makedirs("images/model", exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(
        cellText=df.round(2).values,
        colLabels=df.columns,
        rowLabels=df.index,
        loc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    plt.savefig("images/model/classification_report.png", bbox_inches='tight')
    plt.close()

    print("📸 Classification report image saved!")


def train_model():
    X = scipy.sparse.load_npz("data/X_vectors.npz")
    y = pd.read_csv("data/y_labels.csv")['sentiment']

    print("🔹 Data Loaded:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 🔥 BEST CONFIG FOR TEXT
    model = LogisticRegression(
        max_iter=1000,
        C=2,
        solver='liblinear'
    )

    model.fit(X_train, y_train)

    print("\n✅ Model trained!")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("\n🎯 Accuracy:", round(accuracy * 100, 2), "%")

    report_dict = classification_report(y_test, y_pred, output_dict=True)

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\n📉 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    save_classification_report_image(report_dict)

    pickle.dump(model, open("models/sentiment_model.pkl", "wb"))

    print("\n💾 Model saved!")


if __name__ == "__main__":
    train_model()