import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from colorama import init, Fore, Style

# Initialize colorama
init(autoreset=True)

# Load CSVs
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')

# Compute average rating per movie
avg_ratings = ratings.groupby('MovieID')['Rating'].mean().reset_index()
avg_ratings.rename(columns={'Rating': 'AvgRating'}, inplace=True)

# Merge average ratings into movies dataframe
movies = pd.merge(movies, avg_ratings, on='MovieID', how='left')
movies['AvgRating'] = movies['AvgRating'].fillna(0)  # fill NaN with 0

# Combine features for similarity
movies['combined_features'] = movies['Language'] + ' ' + movies['Genre']

# TF-IDF vectorization
tfidf = TfidfVectorizer()
feature_matrix = tfidf.fit_transform(movies['combined_features'])
similarity = cosine_similarity(feature_matrix)


# Recommendation function with weighting
def recommend(movie_title):
    movie_title = movie_title.strip().lower()
    movies['Title_lower'] = movies['Title'].str.lower()

    if movie_title not in movies['Title_lower'].values:
        return ["Movie not found!"]

    idx = movies[movies['Title_lower'] == movie_title].index[0]
    sim_scores = list(enumerate(similarity[idx]))

    # Multiply similarity score by average rating to weight recommendations
    weighted_scores = [(i[0], i[1] * movies.loc[i[0], 'AvgRating']) for i in sim_scores]

    # Sort by weighted score
    weighted_scores = sorted(weighted_scores, key=lambda x: x[1], reverse=True)

    # Top 5 recommendations (excluding the input movie)
    top_indices = [i[0] for i in weighted_scores if i[0] != idx][:5]

    return [(movies['Title'].iloc[i], movies['AvgRating'].iloc[i]) for i in top_indices]


# ----------------------------
# Styled Console Output
# ----------------------------
print(Fore.CYAN + Style.BRIGHT + "=" * 50)
print(Fore.GREEN + Style.BRIGHT + "🎬  Personalized Movie Recommendation  🎬")
print(Fore.CYAN + Style.BRIGHT + "=" * 50)

movie_input = input(Fore.YELLOW + "Enter a movie name from your CSV: ")
recommended_movies = recommend(movie_input)

print(Fore.MAGENTA + "\nRecommended movies (with average rating):")
print(Fore.CYAN + "-" * 40)
for i, (title, rating) in enumerate(recommended_movies, start=1):
    print(Fore.GREEN + f"{i}. {title}  ⭐ {rating:.1f}")
print(Fore.CYAN + "-" * 40)
print(Fore.CYAN + Style.BRIGHT + "Thank you for using the Movie Recommender! 🎥")
