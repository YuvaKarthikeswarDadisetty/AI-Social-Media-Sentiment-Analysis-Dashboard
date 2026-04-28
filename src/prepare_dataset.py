import pandas as pd

# STEP 1: Load dataset
df = pd.read_csv("data/sentiment140.csv", encoding='latin-1', header=None)

# STEP 2: Rename columns
df.columns = ["sentiment", "id", "date", "query", "user", "text"]

# STEP 3: Select only required columns
df = df[['text', 'sentiment']]

# STEP 4: Convert sentiment labels (0 → negative, 4 → positive)
df['sentiment'] = df['sentiment'].replace({0: 'negative', 4: 'positive'})

# STEP 5: Reduce dataset size (for faster training)
df = df.sample(n=5000, random_state=42)

# STEP 6: Create neutral samples (optional but recommended)
neutral_samples = df.sample(n=1000, random_state=42).copy()
neutral_samples['sentiment'] = 'neutral'

# STEP 7: Combine datasets
df = pd.concat([df, neutral_samples], ignore_index=True)

# STEP 8: Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# STEP 9: Save final dataset
df.to_csv("data/final_dataset.csv", index=False)

# STEP 10: Verification
print("✅ Dataset preparation completed!\n")

print("🔹 Dataset Preview:")
print(df.head(), "\n")

print("🔹 Sentiment Distribution:")
print(df['sentiment'].value_counts())