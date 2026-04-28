import pandas as pd

# Load dataset
df = pd.read_csv("data/sentiment140.csv", encoding='latin-1', header=None)

# Rename columns
df.columns = ["sentiment", "id", "date", "query", "user", "text"]

print(df.head())