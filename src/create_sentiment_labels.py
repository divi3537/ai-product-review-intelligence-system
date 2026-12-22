
import pandas as pd

# Load the processed dataset
df = pd.read_csv(
    "data/processed/processed_reviews.csv",
    low_memory=False
)

# Remove rows where ratings are missing
df = df.dropna(subset=["reviews.rating"])

# Create sentiment labels
def get_sentiment(rating):

    if rating <= 2:
        return "Negative"

    elif rating == 3:
        return "Neutral"

    else:
        return "Positive"


# Apply the function to every rating
df["sentiment"] = df["reviews.rating"].apply(get_sentiment)

# Display sentiment counts
print("Sentiment Distribution:")
print(df["sentiment"].value_counts())

# Save the dataset with sentiment labels
df.to_csv(
    "data/processed/sentiment_reviews.csv",
    index=False
)

print("\nDataset shape:", df.shape)
print("Sentiment dataset saved successfully!")
