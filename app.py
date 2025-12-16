from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load movies CSV
movies = pd.read_csv('movies.csv')
movies['combined_features'] = movies['Language'] + ' ' + movies['Genre']

tfidf = TfidfVectorizer()
feature_matrix = tfidf.fit_transform(movies['combined_features'])
similarity = cosine_similarity(feature_matrix)


def recommend(movie_title):
    if movie_title not in movies['Title'].values:
        return ["Movie not found!"]
    idx = movies[movies['Title'] == movie_title].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]
    movie_indices = [i[0] for i in sim_scores]
    return movies['Title'].iloc[movie_indices].tolist()


# Home page
@app.route("/", methods=["GET", "POST"])
def home():
    recommended = []
    if request.method == "POST":
        movie = request.form.get("movie")
        recommended = recommend(movie)
    return """
        <h1>Movie Recommendation</h1>
        <form method="post">
            Enter a movie: <input type="text" name="movie">
            <input type="submit" value="Recommend">
        </form>
        <h2>Recommendations:</h2>
        <ul>
            """ + "".join(f"<li>{m}</li>" for m in recommended) + "</ul>"


if __name__ == "__main__":
    app.run(debug=True)
