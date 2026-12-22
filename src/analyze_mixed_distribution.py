
import pandas as pd

# Load mixed-opinion reviews
df = pd.read_csv(
    "data/processed/mixed_opinion_reviews.csv",
    low_memory=False
)

print("Total mixed-opinion reviews:", len(df))

# Count sentiment labels
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# Calculate sentiment percentages
print("\nSentiment percentages:")
print(
    df["sentiment"].value_counts(normalize=True) * 100
)

# Count ratings
print("\nRating distribution:")
print(df["reviews.rating"].value_counts().sort_index())

# Compare ratings and sentiment labels
print("\nRating and sentiment relationship:")
print(
    pd.crosstab(
        df["reviews.rating"],
        df["sentiment"]
    )
)

print("\nAnalysis completed!")
