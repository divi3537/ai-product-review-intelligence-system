# AI Product Review Intelligence System
## Live Demo

[Try the AI Product Review Intelligence System](https://ai-appuct-review-intelligence-system-4njwfwqvzvycvgxbzl7vl9.streamlit.app/)
An end-to-end Machine Learning and Natural Language Processing project that analyzes customer product reviews, predicts sentiment, identifies common customer complaints, and generates actionable business recommendations.

## Project Overview

Customer reviews contain valuable information about product quality, customer satisfaction, and potential improvements. However, manually analyzing thousands of reviews is time-consuming.

The AI Product Review Intelligence System automates this process using Natural Language Processing (NLP), Machine Learning, and an interactive Streamlit dashboard.

Users can upload a customer reviews CSV file and receive sentiment predictions, customer satisfaction insights, product-wise rating analysis, and business recommendations.

## Key Features

- **CSV Upload:** Upload customer product reviews for analysis.
- **Text Preprocessing:** Lowercasing, punctuation removal, stopword removal, and lemmatization.
- **Sentiment Analysis:** Predict Positive, Negative, and Neutral sentiments using a trained Machine Learning model.
- **Customer Satisfaction Analysis:** View sentiment distribution and positive review percentage.
- **Negative Review Analysis:** Identify common words appearing in negative reviews.
- **Product-Wise Analysis:** Calculate average product ratings and compare products.
- **Business Recommendations:** Generate keyword-based recommendations based on common customer complaints.
- **Interactive Dashboard:** Explore results through charts, metrics, and sentiment filters.
- **CSV Export:** Download the analysis results.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Natural Language Processing | NLTK |
| Feature Extraction | TF-IDF |
| Model | Tuned Logistic Regression |
| Visualization | Matplotlib, Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## Machine Learning Approach

### 1. Data Cleaning
- Removed duplicate records.
- Handled missing values.
- Prepared review text for further processing.

### 2. Exploratory Data Analysis
- Analyzed customer rating distributions.
- Examined product ratings.
- Studied recommendation patterns.
- Investigated sentiment distribution.

### 3. Sentiment Label Creation

Sentiment labels were generated from customer ratings:

| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

### 4. Text Preprocessing

The review text was processed using:
- Lowercasing
- Punctuation and special-character removal
- Stopword removal
- Lemmatization

### 5. Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert textual reviews into numerical features.

Configuration:
- Maximum features: 10,000
- N-gram range: (1, 2)

### 6. Model Training

Multiple Machine Learning models and class-weight configurations were evaluated.

The final selected model was a tuned Logistic Regression model with custom class weights to improve performance on underrepresented sentiment classes.

## Model Performance

Final test-set evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 92.61% |
| Macro F1-score | 0.54 |

Class-wise performance:

| Sentiment | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.41 | 0.41 | 0.41 |
| Neutral | 0.30 | 0.21 | 0.25 |
| Positive | 0.96 | 0.97 | 0.97 |

**Important:** The dataset is highly imbalanced, with positive reviews forming the majority. Therefore, accuracy alone does not represent the model's performance across all sentiment classes. The macro F1-score and class-wise metrics provide a more complete evaluation.

## Project Structure

```text
ai_product_review/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── tuned_logistic_model.pkl
│
├── notebooks/
│
├── reports/
│
├── src/
│   ├── analyze_mixed_distribution.py
│   ├── analyze_mixed_reviews.py
│   ├── clean_data.py
│   ├── create_sentiment_labels.py
│   ├── eda.py
│   ├── error_analysis.py
│   ├── inspect_dataset.py
│   ├── prepare_features.py
│   ├── preprocess_text.py
│   ├── split_data.py
│   ├── test_prediction.py
│   ├── train_balanced_svm.py
│   ├── train_model.py
│   ├── train_svm_model.py
│   └── tune_logistic_weights.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/divi3537/ai-product-review-intelligence-system.git
```

### 2. Navigate to the project directory

```bash
cd ai-product-review-intelligence-system
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/app.py
```

### 5. Open the application

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Input Dataset Requirements

Upload a CSV file containing a column named:

```text
reviews.text
```

The application can also perform product-wise rating analysis when the following columns are available:

- `name`
- `reviews.rating`

## Business Insights

The application generates keyword-based recommendations covering areas such as:

- Product quality
- Delivery and shipping
- Battery problems
- Product performance
- Pricing concerns
- Customer service
- Product usability

These recommendations use predefined keyword rules and are not generated by a separately trained recommendation model.

## Limitations and Future Improvements

- Improve neutral and negative sentiment classification.
- Address class imbalance using additional training strategies.
- Explore transformer-based NLP models such as BERT.
- Improve complaint identification and feature extraction.
- Develop more advanced customer feedback clustering.
- Add more detailed business intelligence reports.

## Deployment

The application is deployed using Streamlit Community Cloud.

Users can upload customer review CSV files and interact with the sentiment analysis dashboard through the deployed application.

## Author

**Divya Kankara**

GitHub: https://github.com/divi3537

---

*This project was developed as an end-to-end Machine Learning and NLP application, covering data preprocessing, exploratory data analysis, model training, model evaluation, frontend development, integration, and cloud deployment.*
