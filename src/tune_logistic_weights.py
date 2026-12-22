
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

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

# Create the original training and testing split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Divide training data into training and validation data
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Different class weight configurations
weight_options = {
    "No weights": None,

    "Balanced": "balanced",

    "Custom 1": {
        "Negative": 3,
        "Neutral": 2,
        "Positive": 1
    },

    "Custom 2": {
        "Negative": 5,
        "Neutral": 3,
        "Positive": 1
    },

    "Custom 3": {
        "Negative": 8,
        "Neutral": 4,
        "Positive": 1
    }
}

# Store experiment results
results = []

best_model = None
best_macro_f1 = -1
best_name = None

# Train and evaluate each configuration on validation data
for name, weights in weight_options.items():

    print("\n" + "=" * 60)
    print("Experiment:", name)
    print("=" * 60)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2)
        )),

        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight=weights
        ))
    ])

    print("Training model...")

    model.fit(X_subtrain, y_subtrain)

    # Predict validation data
    y_val_pred = model.predict(X_val)

    # Calculate macro F1 score
    macro_f1 = f1_score(
        y_val,
        y_val_pred,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(y_val, y_val_pred)

    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_val_pred,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    # Select the model with the highest macro F1
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_name = name

# Display experiment comparison
print("\n" + "=" * 60)
print("EXPERIMENT COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

print("\nBest configuration:", best_name)
print("Best validation Macro F1:", best_macro_f1)

# Retrain the selected configuration on all training data
print("\nRetraining the selected model...")

best_model.fit(X_train, y_train)

# Evaluate on the held-out test data
y_test_pred = best_model.predict(X_test)

print("\nFinal Test Accuracy:")
print(accuracy_score(y_test, y_test_pred))

print("\nFinal Test Classification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    zero_division=0
))

print("\nFinal Test Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# Save the selected model separately
joblib.dump(
    best_model,
    "models/tuned_logistic_model.pkl"
)

print("\nTuned Logistic Regression model saved successfully!")
