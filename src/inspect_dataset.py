
import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/reviews.csv")

# Display the first five rows
print(df.head())

# Display the number of rows and columns
print(df.shape)

# Display all column names
print(df.columns)

# Display dataset information
print(df.info())
# Check missing values in each column
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())