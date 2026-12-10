
import pandas as pd

# Load movie ratings
ratings = pd.read_csv(
    "data/ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# Load movie information
movies = pd.read_csv(
    "data/ml-100k/u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)

# Display first five records
print("\nMOVIE RATINGS")
print(ratings.head())

print("\nMOVIE DETAILS")
print(movies.head())

# Dataset statistics
print("\nDATASET STATISTICS")
print("Total Ratings:", len(ratings))
print("Total Users:", ratings["user_id"].nunique())
print("Total Movies Rated:", ratings["movie_id"].nunique())
print("Total Movies:", len(movies))

# Check missing values
print("\nMISSING VALUES")
print(ratings.isnull().sum())
print(movies.isnull().sum())