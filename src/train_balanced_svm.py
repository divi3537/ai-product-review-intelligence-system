
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline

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

# Split the dataset before oversampling
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Original training distribution:")
print(y_train.value_counts())

# Create the model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )),

    ("oversampler", RandomOverSampler(
        random_state=42
    )),

    ("classifier", LinearSVC(
        class_weight=None,
        random_state=42
    ))
])

# Train the model
print("\nTraining the balanced LinearSVC model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Display balanced training distribution
print("\nBalanced training distribution:")
print(model.named_steps["oversampler"].fit_resample(
    model.named_steps["tfidf"].transform(X_train),
    y_train
)[1].value_counts())

# Make predictions on original test data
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

# Save the balanced model
joblib.dump(
    model,
    "models/balanced_svm_model.pkl"
)

print("\nBalanced LinearSVC model saved successfully!")
