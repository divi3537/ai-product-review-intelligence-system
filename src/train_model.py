
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# Load the sentiment dataset
df = pd.read_csv(
    "data/processed/sentiment_reviews.csv",
    low_memory=False
)

# Remove missing and empty review texts
df = df.dropna(subset=["final_text"])

df["final_text"] = df["final_text"].astype(str).str.strip()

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

# Create the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train the model
print("Training the improved model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model
joblib.dump(
    model,
    "models/sentiment_model.pkl"
)

print("\nImproved model saved successfully!")
