import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
data = pd.read_csv("movies.csv")

# Display first 5 rows
print("First 5 Rows:")
print(data.head())

# Display shape
print("\nShape of Dataset:")
print(data.shape)

# Display dataset information
print("\nDataset Information:")
data.info()

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum()) 

# Select only required columns
data = data[['title', 'genres']]

# Fill missing values
data['genres'] = data['genres'].fillna('')

print("\nProcessed Dataset:")
print(data.head())

# Create a combined feature
data["combined_features"] = data["genres"]

# Convert text into vectors
cv = CountVectorizer()

count_matrix = cv.fit_transform(data["combined_features"])

# Calculate cosine similarity
cosine_sim = cosine_similarity(count_matrix)

print("\nCosine Similarity Matrix Created Successfully!")

# Movie Recommendation Function
def recommend_movie(movie_name):
    
    movie_name = movie_name.lower()

    for index, row in data.iterrows():

        if row["title"].lower() == movie_name:

            similarity_scores = list(enumerate(cosine_sim[index]))

            sorted_movies = sorted(
                similarity_scores,
                key=lambda x: x[1],
                reverse=True
            )

            print("\nRecommended Movies:\n")

            count = 0

            for movie in sorted_movies[1:11]:

                print(data.iloc[movie[0]]["title"])

                count += 1

                if count == 10:
                    break

            return

    print("Movie not found.")

movie = input("\nEnter a movie name: ")

recommend_movie(movie) 