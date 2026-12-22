
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the sentiment dataset
df = pd.read_csv(
    "data/processed/sentiment_reviews.csv",
    low_memory=False
)

# Remove missing and empty review texts
df = df.dropna(subset=["final_text"])
df["final_text"] = df["final_text"].str.strip()
df = df[df["final_text"] != ""]

# Separate input and output
X = df["final_text"]
y = df["sentiment"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("Total reviews:", len(X))

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))

print("\nTraining sentiment distribution:")
print(y_train.value_counts())

print("\nTesting sentiment distribution:")
print(y_test.value_counts())
