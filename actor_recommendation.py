
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading IMDb data...")

# 1. Load datasets
names = pd.read_csv(
    "name_basics_small.csv",
    usecols=["nconst", "primaryName"],
    dtype="string"
)

credits = pd.read_csv(
    "actor_credits.csv",
    dtype="string"
)

titles = pd.read_csv(
    "title_basics_small.csv",
    usecols=["tconst", "primaryTitle", "genres"],
    dtype="string"
)

# 2. Connect actors with their works and genres
print("Preparing actor profiles...")

credits = credits.merge(
    titles,
    on="tconst",
    how="inner"
)

credits["genres"] = credits["genres"].fillna("")

# 3. Prepare genre features
def prepare_genres(value):
    genres = [
        genre.strip()
        for genre in value.split(",")
        if genre.strip() and genre.strip() != "\\N"
    ]

    return " ".join(
        ["genre_" + genre for genre in genres] * 2
    )

credits["genre_features"] = credits["genres"].apply(
    prepare_genres
)

# 4. Create actor features
credits["feature_text"] = (
    "work_" + credits["tconst"] + " " +
    credits["genre_features"]
)

# 5. Build one profile for each actor
profiles = credits.groupby("nconst").agg(
    feature_text=("feature_text", " ".join),
    title_ids=("tconst", lambda x: set(x))
).reset_index()

# 6. Add actor names
profiles = profiles.merge(
    names.drop_duplicates(subset=["nconst"]),
    on="nconst",
    how="inner"
)

profiles = profiles.dropna(
    subset=["primaryName"]
).reset_index(drop=True)

print("Number of actor profiles:", len(profiles))

# 7. Prepare work information
title_lookup = (
    titles.drop_duplicates(subset=["tconst"])
    .set_index("tconst")[["primaryTitle", "genres"]]
    .to_dict("index")
)

# 8. Build TF-IDF model
print("Building TF-IDF model...")

vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b",
    lowercase=False,
    min_df=2,
    max_features=100000,
    sublinear_tf=True
)

actor_matrix = vectorizer.fit_transform(
    profiles["feature_text"]
)

print("Actor recommendation model is ready!")


# 9. Search for actors
def search_actors(query, limit=20):

    query = query.strip().lower()

    if not query:
        return []

    results = profiles[
        profiles["primaryName"].str.lower().str.contains(
            query,
            regex=False,
            na=False
        )
    ]

    return (
        results["primaryName"]
        .drop_duplicates()
        .head(limit)
        .tolist()
    )


# 10. Recommend similar actors
def recommend_actors(actor_name, number=5):

    matches = profiles[
        profiles["primaryName"].str.lower()
        == actor_name.strip().lower()
    ]

    if matches.empty:
        print("Actor not found!")
        return pd.DataFrame()

    actor_index = matches.index[0]

    # Calculate cosine similarity
    similarities = (
        actor_matrix[actor_index] @ actor_matrix.T
    ).toarray().flatten()

    similarities[actor_index] = -1

    candidate_indices = np.argsort(similarities)[::-1][:number]

    recommendations = []

    selected_titles = set(
        profiles.iloc[actor_index]["title_ids"]
    )

    for index in candidate_indices:

        candidate = profiles.iloc[index]

        candidate_titles = set(candidate["title_ids"])

        shared_titles = selected_titles.intersection(
            candidate_titles
        )

        shared_work_names = []
        shared_work_genres = set()

        for title_id in sorted(shared_titles):

            work = title_lookup.get(title_id)

            if work is None:
                continue

            work_name = work["primaryTitle"]

            if pd.notna(work_name):
                shared_work_names.append(str(work_name))

            work_genres = work["genres"]

            if pd.notna(work_genres):
                for genre in str(work_genres).split(","):
                    genre = genre.strip()

                    if genre and genre != "\\N":
                        shared_work_genres.add(genre)

        recommendations.append({
            "Actor": candidate["primaryName"],
            "Similarity": round(
                float(similarities[index]) * 100, 2
            ),
            "Shared Works Count": len(shared_titles),
            "Shared Work Titles": ", ".join(shared_work_names),
            "Common Genres": ", ".join(
                sorted(shared_work_genres)
            )
        })

    return pd.DataFrame(recommendations)


# 11. Test the recommendation system
if __name__ == "__main__":

    print("\nSearching for Leonardo DiCaprio...")
    print(search_actors("Leonardo DiCaprio"))

    print("\nSimilar actors:")

    result = recommend_actors(
        "Leonardo DiCaprio",
        number=5
    )

    print(result.to_string(index=False))
