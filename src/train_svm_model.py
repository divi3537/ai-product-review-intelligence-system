
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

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

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create the LinearSVC pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )),

    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))
])

# Train the model
print("Training the LinearSVC model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model separately
joblib.dump(
    model,
    "models/linear_svc_model.pkl"
)

print("\nLinearSVC model saved successfully!")
