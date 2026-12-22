import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from collections import Counter

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Product Review Intelligence System",
    page_icon="📊",
    layout="wide"
)


# --------------------------------
# DOWNLOAD REQUIRED NLTK RESOURCES
# --------------------------------

@st.cache_resource
def download_nltk_resources():
    """Download NLTK data required by the app, if it is not available."""
    resources = {
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }

    for package, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            downloaded = nltk.download(package, quiet=True)
            if not downloaded:
                raise RuntimeError(
                    f"Unable to download the NLTK resource: {package}"
                )

    return True


try:
    download_nltk_resources()
except Exception as error:
    st.error(f"Unable to prepare required language resources: {error}")
    st.stop()




# --------------------------------
# TEXT PREPROCESSING
# --------------------------------

stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "nor", "never"}

lemmatizer = WordNetLemmatizer()


def preprocess_review(review):

    if pd.isna(review):
        return ""

    review = str(review).lower()

    review = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        review
    )

    review = re.sub(
        r"\s+",
        " ",
        review
    ).strip()

    words = review.split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in filtered_words
    ]

    return " ".join(lemmatized_words)


# --------------------------------
# BUSINESS RECOMMENDATIONS
# --------------------------------

def generate_recommendations(complaint_words):

    recommendations = []

    complaint_categories = {

        "Product Quality": {
            "keywords": [
                "broken", "damage", "defective",
                "poor", "quality", "broke"
            ],
            "recommendation": (
                "Improve product quality checks and inspect "
                "products before shipping."
            )
        },

        "Delivery and Shipping": {
            "keywords": [
                "delivery", "shipping", "late",
                "arrived", "package", "shipment"
            ],
            "recommendation": (
                "Improve delivery tracking, packaging and "
                "shipping processes."
            )
        },

        "Battery Problems": {
            "keywords": [
                "battery", "charging", "charge",
                "power", "drain"
            ],
            "recommendation": (
                "Investigate battery performance and charging "
                "issues. Improve battery testing."
            )
        },

        "Performance Problems": {
            "keywords": [
                "slow", "speed", "freeze",
                "lag", "crash", "hang"
            ],
            "recommendation": (
                "Optimize product performance and investigate "
                "freezing, lagging and software issues."
            )
        },

        "Price Concerns": {
            "keywords": [
                "expensive", "price", "cost",
                "money", "overpriced"
            ],
            "recommendation": (
                "Review product pricing and consider whether "
                "the features provide sufficient value."
            )
        },

        "Customer Service": {
            "keywords": [
                "support", "service", "help",
                "response", "refund", "return"
            ],
            "recommendation": (
                "Improve customer support response times and "
                "make refunds and returns easier."
            )
        },

        "Usability Problems": {
            "keywords": [
                "difficult", "confusing", "complicated",
                "interface", "setup", "install"
            ],
            "recommendation": (
                "Simplify product setup and improve the "
                "user experience and instructions."
            )
        }
    }

    for category, details in complaint_categories.items():

        matched_words = []

        for word in details["keywords"]:

            if complaint_words.get(word, 0) > 0:
                matched_words.append(word)

        if matched_words:

            recommendations.append({
                "Category": category,
                "Complaint Words": ", ".join(matched_words),
                "Recommendation": details["recommendation"]
            })

    return recommendations


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    return joblib.load(
        "models/tuned_logistic_model.pkl"
    )


model = load_model()


# --------------------------------
# APPLICATION TITLE
# --------------------------------

st.title("AI Product Review Intelligence System")

st.write(
    "Analyze customer reviews using Machine Learning "
    "and Natural Language Processing."
)

st.divider()


# --------------------------------
# UPLOAD CSV FILE
# --------------------------------

st.header("Upload Customer Reviews")

uploaded_file = st.file_uploader(
    "Upload your reviews CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(
            uploaded_file,
            low_memory=False
        )

        st.subheader("Dataset Preview")

        st.write("Number of Rows:", df.shape[0])
        st.write("Number of Columns:", df.shape[1])

        st.dataframe(
            df.head(),
            use_container_width=True
        )

    except Exception as error:

        st.error(f"Unable to read CSV file: {error}")
        st.stop()


    # --------------------------------
    # CHECK REQUIRED COLUMN
    # --------------------------------

    if "reviews.text" not in df.columns:

        st.error(
            "The uploaded CSV must contain a "
            "'reviews.text' column."
        )

    else:

        # --------------------------------
        # SESSION STATE
        # --------------------------------

        file_signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.get("file_signature") != file_signature:

            st.session_state["file_signature"] = file_signature

            st.session_state.pop(
                "analysis_df",
                None
            )


        # --------------------------------
        # ANALYZE REVIEWS
        # --------------------------------

        if st.button("Analyze Reviews"):

            with st.spinner("Analyzing customer reviews..."):

                try:

                    df["final_text"] = df[
                        "reviews.text"
                    ].apply(preprocess_review)

                    # Identify reviews that contain usable text
                    valid_reviews = df["final_text"].str.strip() != ""

                    df["predicted_sentiment"] = "Not Available"

                    # Predict only for valid reviews
                    if valid_reviews.any():

                        df.loc[
                            valid_reviews,
                            "predicted_sentiment"
                        ] = model.predict(
                            df.loc[
                                valid_reviews,
                                "final_text"
                            ]
                        )

                    st.session_state["analysis_df"] = df.copy()

                    st.success("Review analysis completed!")

                except Exception as error:

                    st.error(
                        f"Error during review analysis: {error}"
                    )


        # --------------------------------
        # DISPLAY RESULTS
        # --------------------------------

        if "analysis_df" in st.session_state:

            results = st.session_state["analysis_df"]

            st.divider()

            st.header("Sentiment Analysis Results")


            # --------------------------------
            # SENTIMENT DISTRIBUTION
            # --------------------------------

            valid_predictions = results[
                results["predicted_sentiment"].isin(
                    ["Positive", "Negative", "Neutral"]
                )
            ]

            sentiment_counts = (
                valid_predictions["predicted_sentiment"]
                .value_counts()
            )

            st.subheader("Sentiment Distribution")

            if not sentiment_counts.empty:
                st.bar_chart(sentiment_counts)
            else:
                st.info("No valid reviews available for prediction.")


            # --------------------------------
            # SENTIMENT METRICS
            # --------------------------------

            positive_count = int(
                sentiment_counts.get("Positive", 0)
            )

            negative_count = int(
                sentiment_counts.get("Negative", 0)
            )

            neutral_count = int(
                sentiment_counts.get("Neutral", 0)
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Positive Reviews", positive_count)
            col2.metric("Negative Reviews", negative_count)
            col3.metric("Neutral Reviews", neutral_count)


            # --------------------------------
            # INVALID REVIEW COUNT
            # --------------------------------

            invalid_count = int(
                (results["predicted_sentiment"] == "Not Available").sum()
            )

            st.caption(
                f"Reviews skipped because they were empty or invalid: "
                f"{invalid_count}"
            )


            # --------------------------------
            # CUSTOMER SATISFACTION
            # --------------------------------

            st.divider()

            st.subheader("Customer Satisfaction")

            total_valid_reviews = len(valid_predictions)

            if total_valid_reviews > 0:

                satisfaction_percentage = (
                    positive_count / total_valid_reviews
                ) * 100

                st.metric(
                    "Customer Satisfaction Percentage",
                    f"{satisfaction_percentage:.2f}%"
                )

                st.progress(
                    satisfaction_percentage / 100
                )

                st.caption(
                    "Percentage of valid reviews predicted as Positive "
                    "by the machine learning model."
                )

            else:

                st.info(
                    "Customer satisfaction cannot be calculated "
                    "because there are no valid reviews."
                )


            # --------------------------------
            # NEGATIVE REVIEW ANALYSIS
            # --------------------------------

            st.divider()

            st.header("Negative Review Analysis")

            negative_reviews = results[
                results["predicted_sentiment"] == "Negative"
            ]

            st.metric(
                "Total Negative Reviews",
                len(negative_reviews)
            )

            st.subheader("Customer Complaints")

            if len(negative_reviews) > 0:

                st.dataframe(
                    negative_reviews[["reviews.text"]],
                    use_container_width=True
                )

            else:

                st.info("No negative reviews found.")


            # --------------------------------
            # COMMON NEGATIVE WORDS
            # --------------------------------

            st.subheader("Most Common Complaint Words")

            complaint_words = Counter()

            if len(negative_reviews) > 0:

                all_negative_words = " ".join(
                    negative_reviews["final_text"].fillna("")
                ).split()

                complaint_words = Counter(
                    all_negative_words
                )

                common_words = pd.DataFrame(
                    complaint_words.most_common(15),
                    columns=["Word", "Frequency"]
                )

                st.bar_chart(
                    common_words.set_index("Word")
                )

                st.dataframe(
                    common_words,
                    use_container_width=True
                )

            else:

                st.info("No complaint words available.")


            # --------------------------------
            # PRODUCT-WISE ANALYSIS
            # --------------------------------

            st.divider()

            st.header("Product-Wise Analysis")

            if (
                "name" in results.columns
                and "reviews.rating" in results.columns
            ):

                product_data = results[
                    ["name", "reviews.rating"]
                ].copy()

                product_data["reviews.rating"] = pd.to_numeric(
                    product_data["reviews.rating"],
                    errors="coerce"
                )

                product_data = product_data.dropna(
                    subset=["name", "reviews.rating"]
                )

                product_data["name"] = (
                    product_data["name"].astype(str).str.strip()
                )

                product_data = product_data[
                    product_data["name"] != ""
                ]

                if not product_data.empty:

                    product_summary = (
                        product_data
                        .groupby("name")
                        .agg(
                            Average_Rating=("reviews.rating", "mean"),
                            Total_Reviews=("reviews.rating", "count")
                        )
                        .reset_index()
                    )

                    product_summary["Average_Rating"] = (
                        product_summary["Average_Rating"].round(2)
                    )

                    st.subheader("Product Rating Overview")

                    reliable_products = product_summary[
                        product_summary["Total_Reviews"] >= 5
                    ]

                    if not reliable_products.empty:

                        highest_rated = reliable_products.sort_values(
                            "Average_Rating",
                            ascending=False
                        ).head(10)

                        lowest_rated = reliable_products.sort_values(
                            "Average_Rating",
                            ascending=True
                        ).head(10)

                        col1, col2 = st.columns(2)

                        with col1:

                            st.subheader("Highest Rated Products")

                            st.dataframe(
                                highest_rated,
                                use_container_width=True
                            )

                        with col2:

                            st.subheader("Lowest Rated Products")

                            st.dataframe(
                                lowest_rated,
                                use_container_width=True
                            )

                    else:

                        st.info(
                            "Not enough products have at least "
                            "5 ratings for a reliable ranking."
                        )

                    st.subheader("Average Rating by Product")

                    st.bar_chart(
                        product_summary.set_index("name")[
                            "Average_Rating"
                        ]
                    )

                    st.subheader("Complete Product Summary")

                    st.dataframe(
                        product_summary.sort_values(
                            "Average_Rating",
                            ascending=False
                        ),
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No valid product names and ratings were found."
                    )

            else:

                st.info(
                    "Product-wise analysis requires both "
                    "'name' and 'reviews.rating' columns."
                )


            # --------------------------------
            # BUSINESS RECOMMENDATIONS
            # --------------------------------

            st.divider()

            st.header("Business Recommendations")

            st.write(
                "Recommendations generated from frequently "
                "occurring words in predicted negative reviews."
            )

            if len(negative_reviews) > 0:

                recommendation_data = generate_recommendations(
                    complaint_words
                )

                if recommendation_data:

                    recommendation_df = pd.DataFrame(
                        recommendation_data
                    )

                    st.subheader("Suggested Improvements")

                    for index, recommendation in enumerate(
                        recommendation_data,
                        start=1
                    ):

                        st.markdown(
                            f"**{index}. {recommendation['Category']}**"
                        )

                        st.write(
                            "Complaint words:",
                            recommendation["Complaint Words"]
                        )

                        st.info(
                            recommendation["Recommendation"]
                        )

                    st.subheader("Recommendations Summary")

                    st.dataframe(
                        recommendation_df,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No matching complaint categories were "
                        "identified from the negative reviews."
                    )

            else:

                st.info(
                    "No negative reviews available to generate "
                    "business recommendations."
                )


            # --------------------------------
            # SENTIMENT FILTER
            # --------------------------------

            st.divider()

            st.subheader("Filter Reviews")

            selected_sentiment = st.selectbox(
                "Select Sentiment",
                [
                    "All",
                    "Positive",
                    "Negative",
                    "Neutral",
                    "Not Available"
                ]
            )

            if selected_sentiment == "All":

                filtered_results = results

            else:

                filtered_results = results[
                    results["predicted_sentiment"]
                    == selected_sentiment
                ]

            st.write(
                "Number of reviews:",
                len(filtered_results)
            )

            st.dataframe(
                filtered_results[
                    [
                        "reviews.text",
                        "predicted_sentiment"
                    ]
                ],
                use_container_width=True
            )


            # --------------------------------
            # DOWNLOAD RESULTS
            # --------------------------------

            st.divider()

            st.subheader("Download Analysis Results")

            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Sentiment Results",
                data=csv,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )


else:

    st.info(
        "Please upload a customer reviews CSV file to begin."
    )
