
import joblib

# Load the saved model
model = joblib.load("models/sentiment_model.pkl")

# Create sample customer reviews
reviews = [
    "This product is amazing and works perfectly",
    "The product is terrible and stopped working",
    "The product is okay but nothing special",
    "I absolutely love this product",
    "Very poor quality and disappointing experience"
]

# Predict sentiment
predictions = model.predict(reviews)

# Display predictions
print("Sentiment Predictions:\n")

for review, prediction in zip(reviews, predictions):

    print("Review:", review)
    print("Predicted Sentiment:", prediction)
    print("-" * 60)
