import pandas as pd

# Load the original dataset
df = pd.read_csv("data/raw/reviews.csv", low_memory=False)

print("Original dataset shape:", df.shape)

# Remove columns that are almost entirely empty
columns_to_drop = [
    "reviews.didPurchase",
    "reviews.id",
    "reviews.userCity",
    "reviews.userProvince"
]

df = df.drop(columns=columns_to_drop)

# Remove rows where review text is missing
df = df.dropna(subset=["reviews.text"])

# Remove extra spaces from review text
df["reviews.text"] = df["reviews.text"].str.strip()

# Remove rows containing empty review text
df = df[df["reviews.text"] != ""]

# Convert ratings into numeric values
df["reviews.rating"] = pd.to_numeric(
    df["reviews.rating"], errors="coerce"
)

# Save the cleaned dataset
df.to_csv("data/processed/cleaned_reviews.csv", index=False)

print("Cleaned dataset shape:", df.shape)
print("Missing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned dataset saved successfully!")