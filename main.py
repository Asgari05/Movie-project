import pandas as pd

# Load CSV files
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')

# Check the first few rows
print(movies.head())
print(ratings.head())
