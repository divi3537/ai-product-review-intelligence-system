
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

# Load the cleaned dataset
df = pd.read_csv(
    "data/processed/cleaned_reviews.csv",
    low_memory=False
)

# Convert review text to lowercase
df["cleaned_text"] = df["reviews.text"].str.lower()

# Display original and lowercase reviews
print("Original Review:")
print(df["reviews.text"].iloc[0])

print("\nLowercase Review:")
print(df["cleaned_text"].iloc[0])

# Remove punctuation and special characters
df["cleaned_text"] = df["cleaned_text"].str.replace(
    r"[^a-zA-Z0-9\s]",
    " ",
    regex=True
)

# Remove extra spaces
df["cleaned_text"] = df["cleaned_text"].str.replace(
    r"\s+",
    " ",
    regex=True
).str.strip()

# Display the results
print("\nText after removing punctuation:")
print(df["cleaned_text"].iloc[0])

# Tokenize the cleaned reviews
df["tokens"] = df["cleaned_text"].str.split()

# Display tokenized review
print("\nTokenized Review:")
print(df["tokens"].iloc[0])

# Get the English stopwords
stop_words = set(stopwords.words("english"))

# Preserve important negation words
stop_words = stop_words - {"not", "no", "nor", "never"}

# Remove stopwords from every review
df["filtered_tokens"] = df["tokens"].apply(
    lambda words: [word for word in words if word not in stop_words]
)

# Display five examples
print("\nStopword Removal Results:")

for i in range(5):
    print("\nOriginal tokens:")
    print(df["tokens"].iloc[i])

    print("After stopword removal:")
    print(df["filtered_tokens"].iloc[i])

# Display total number of processed reviews
print("\nTotal reviews processed:", len(df))

# Create a stemming object
stemmer = PorterStemmer()

# Apply stemming to all reviews
df["stemmed_tokens"] = df["filtered_tokens"].apply(
    lambda words: [stemmer.stem(word) for word in words]
)

# Display five examples
print("\nStemming Results:")

for i in range(5):
    print("\nBefore stemming:")
    print(df["filtered_tokens"].iloc[i])

    print("After stemming:")
    print(df["stemmed_tokens"].iloc[i])

# Create a lemmatization object
lemmatizer = WordNetLemmatizer()

# Apply lemmatization to all reviews
df["lemmatized_tokens"] = df["filtered_tokens"].apply(
    lambda words: [lemmatizer.lemmatize(word) for word in words]
)

# Display five examples
print("\nLemmatization Results:")

for i in range(5):
    print("\nBefore lemmatization:")
    print(df["filtered_tokens"].iloc[i])

    print("After lemmatization:")
    print(df["lemmatized_tokens"].iloc[i])

# Combine lemmatized tokens into final cleaned text
df["final_text"] = df["lemmatized_tokens"].apply(
    lambda words: " ".join(words)
)

# Display five examples
print("\nFinal Cleaned Text:")

for i in range(5):
    print("\nOriginal Review:")
    print(df["reviews.text"].iloc[i])

    print("Final Cleaned Review:")
    print(df["final_text"].iloc[i])

# Select the columns needed for later analysis and model training
processed_df = df[
    [
        "name",
        "brand",
        "reviews.rating",
        "reviews.doRecommend",
        "reviews.title",
        "reviews.text",
        "final_text"
    ]
].copy()

# Save the processed dataset
processed_df.to_csv(
    "data/processed/processed_reviews.csv",
    index=False
)

print("\nProcessed dataset shape:", processed_df.shape)
print("Processed dataset saved successfully!")
