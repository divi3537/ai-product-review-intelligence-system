
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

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

# Create the same train-test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get the original reviews corresponding to test data
test_reviews = df.loc[X_test.index].copy()

# Load the three trained models
models = {
    "Logistic Regression": "models/logistic_regression_model.pkl",
    "LinearSVC": "models/linear_svc_model.pkl",
    "Balanced LinearSVC": "models/balanced_svm_model.pkl"
}

# Analyse each model
for model_name, model_path in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Load the saved model
    model = joblib.load(model_path)

    # Predict sentiments
    predictions = model.predict(X_test)

    # Display accuracy
    print("\nAccuracy:", accuracy_score(y_test, predictions))

    # Display classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Create a copy for error analysis
    results = test_reviews[
        ["reviews.text", "sentiment"]
    ].copy()

    results["predicted_sentiment"] = predictions

    # Find incorrectly classified reviews
    errors = results[
        results["sentiment"] != results["predicted_sentiment"]
    ]

    print("\nTotal incorrect predictions:", len(errors))

    # Display five incorrectly classified reviews
    print("\nSample Incorrect Predictions:")

    for index, row in errors.head(5).iterrows():

        print("\nActual sentiment:", row["sentiment"])
        print("Predicted sentiment:", row["predicted_sentiment"])
        print("Customer review:", row["reviews.text"])
        print("-" * 60)

    # Find negative reviews incorrectly predicted as positive
    negative_errors = results[
        (results["sentiment"] == "Negative") &
        (results["predicted_sentiment"] == "Positive")
    ]

    print("\nNegative reviews predicted as Positive:",
          len(negative_errors))
