import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_reviews.csv", low_memory=False)

# Display basic information
print("Dataset shape:", df.shape)

# Analyse customer ratings
print("\nCustomer Rating Distribution:")
print(df["reviews.rating"].value_counts().sort_index())

# Calculate average rating
print("\nAverage Rating:")
print(df["reviews.rating"].mean())

# Calculate median rating
print("\nMedian Rating:")
print(df["reviews.rating"].median())

# Analyse top 10 brands by number of reviews
print("\nTop 10 Brands by Number of Reviews:")

brand_counts = df["brand"].value_counts().head(10)

print(brand_counts)
# Analyse top 10 products by number of reviews
print("\nTop 10 Products by Number of Reviews:")

product_counts = df["name"].value_counts().head(10)

print(product_counts)
# Analyse customer recommendations
print("\nCustomer Recommendation Distribution:")

recommendation_counts = df["reviews.doRecommend"].value_counts()

print(recommendation_counts)

# Calculate recommendation percentages
print("\nRecommendation Percentages:")

print(
    df["reviews.doRecommend"]
    .value_counts(normalize=True)
    .mul(100)
)
# Analyse customer review text

print("\nSample Customer Reviews:")

for review in df["reviews.text"].head(10):
    print("\n", review)

# Calculate average review length

df["review_length"] = df["reviews.text"].str.len()

print("\nAverage Review Length:")
print(df["review_length"].mean())

print("\nLongest Review Length:")
print(df["review_length"].max())

print("\nShortest Review Length:")
print(df["review_length"].min())
# Analyse positive and negative reviews using ratings

print("\nPositive Reviews:")
print(df[df["reviews.rating"] >= 4].shape[0])

print("\nNegative Reviews:")
print(df[df["reviews.rating"] <= 2].shape[0])

print("\nNeutral Reviews:")
print(df[df["reviews.rating"] == 3].shape[0])
# Analyse average ratings by product

print("\nAverage Rating by Product:")

product_ratings = (
    df.groupby("name")["reviews.rating"]
    .mean()
    .sort_values(ascending=False)
)

print(product_ratings.head(10))
# Analyse product ratings along with review counts

print("\nProduct Rating Analysis:")

product_analysis = df.groupby("name").agg(
    average_rating=("reviews.rating", "mean"),
    total_reviews=("reviews.rating", "count")
)

# Consider products with at least 50 ratings
product_analysis = product_analysis[
    product_analysis["total_reviews"] >= 50
]

# Sort by average rating
product_analysis = product_analysis.sort_values(
    by="average_rating",
    ascending=False
)

print(product_analysis.head(10))
# Analyse missing ratings

print("\nMissing Ratings:")

missing_ratings = df["reviews.rating"].isnull().sum()

print("Reviews without ratings:", missing_ratings)

print(
    "Reviews with ratings:",
    df["reviews.rating"].notnull().sum()
)

print(
    "Total reviews:",
    len(df)
)