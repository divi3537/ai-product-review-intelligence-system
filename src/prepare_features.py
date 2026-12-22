
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the sentiment dataset
df = pd.read_csv(
    "data/processed/sentiment_reviews.csv",
    low_memory=False
)

# Check missing values
print("Missing final_text values:", df["final_text"].isnull().sum())

# Remove missing and empty review texts
df = df.dropna(subset=["final_text"])

df["final_text"] = df["final_text"].astype(str).str.strip()

df = df[df["final_text"] != ""]

# Separate review text and sentiment labels
X = df["final_text"]
y = df["sentiment"]

print("\nReviews available for TF-IDF:", len(X))

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000
)

# Convert text into numerical features
X_tfidf = vectorizer.fit_transform(X)

# Display results
print("\nOriginal review:")
print(X.iloc[0])

print("\nTF-IDF matrix shape:")
print(X_tfidf.shape)

print("\nNumber of selected words:")
print(len(vectorizer.get_feature_names_out()))

print("\nFirst 20 selected words:")
print(vectorizer.get_feature_names_out()[:20])

print("\nTF-IDF conversion successful!")
