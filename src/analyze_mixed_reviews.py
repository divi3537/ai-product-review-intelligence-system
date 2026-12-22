
import pandas as pd
import re

# Load the sentiment dataset
df = pd.read_csv(
    "data/processed/sentiment_reviews.csv",
    low_memory=False
)

# Remove rows without review text
df = df.dropna(subset=["reviews.text"])

# Convert review text to lowercase
df["reviews.text"] = df["reviews.text"].astype(str).str.lower()

# Simple positive and negative word lists
positive_words = [
    "good", "great", "excellent", "easy",
    "love", "best", "useful", "amazing",
    "perfect", "fast", "wonderful", "happy"
]

negative_words = [
    "bad", "poor", "slow", "terrible",
    "worst", "problem", "issue", "hate",
    "broken", "difficult", "disappointed",
    "waste", "expensive", "annoying"
]

# Count positive and negative words in each review
def count_words(review, word_list):
    words = re.findall(r"\b\w+\b", review)

    count = 0

    for word in words:
        if word in word_list:
            count += 1

    return count


df["positive_word_count"] = df["reviews.text"].apply(
    lambda review: count_words(review, positive_words)
)

df["negative_word_count"] = df["reviews.text"].apply(
    lambda review: count_words(review, negative_words)
)

# Identify reviews containing both positive and negative words
mixed_reviews = df[
    (df["positive_word_count"] > 0) &
    (df["negative_word_count"] > 0)
].copy()

# Calculate total matching words
mixed_reviews["total_sentiment_words"] = (
    mixed_reviews["positive_word_count"] +
    mixed_reviews["negative_word_count"]
)

# Sort reviews by the number of matching words
mixed_reviews = mixed_reviews.sort_values(
    by="total_sentiment_words",
    ascending=False
)

# Display results
print("Total reviews:", len(df))
print("Mixed-opinion reviews found:", len(mixed_reviews))

print("\nSample mixed-opinion reviews:\n")

for index, row in mixed_reviews.head(15).iterrows():

    print("Review:", row["reviews.text"])
    print("Rating:", row["reviews.rating"])
    print("Sentiment label:", row["sentiment"])
    print("Positive words:", row["positive_word_count"])
    print("Negative words:", row["negative_word_count"])
    print("-" * 60)

# Save the identified reviews
mixed_reviews.to_csv(
    "data/processed/mixed_opinion_reviews.csv",
    index=False
)

print("\nMixed-opinion reviews saved successfully!")
