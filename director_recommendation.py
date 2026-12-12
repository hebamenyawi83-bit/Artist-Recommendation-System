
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

titles = pd.read_csv(
    "title_basics_small.csv",
    usecols=["tconst", "primaryTitle", "genres"],
    dtype="string"
)

print("Loading director credits...")

# 2. Load director credits from IMDb
director_chunks = []
name_ids = set(names["nconst"].dropna())

for chunk in pd.read_csv(
    "title.principals.tsv",
    sep="\t",
    usecols=["tconst", "nconst", "category"],
    dtype="string",
    chunksize=300000
):

    directors = chunk[
        (chunk["category"] == "director") &
        (chunk["nconst"].isin(name_ids))
    ]

    if not directors.empty:
        director_chunks.append(
            directors[["tconst", "nconst"]]
        )

    print("Processed a chunk...")

if not director_chunks:
    raise ValueError("No director credits were found!")

credits = pd.concat(
    director_chunks,
    ignore_index=True
).drop_duplicates()

print("Total director credits:", len(credits))

# 3. Connect directors with available works
credits = credits.merge(
    titles,
    on="tconst",
    how="inner"
)

credits["genres"] = credits["genres"].fillna("")

# 4. Prepare genre features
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

# 5. Create director features
credits["feature_text"] = (
    "work_" + credits["tconst"] + " " +
    credits["genre_features"]
)

# 6. Build director profiles
profiles = credits.groupby("nconst").agg(
    feature_text=("feature_text", " ".join),
    title_ids=("tconst", lambda x: set(x))
).reset_index()

# 7. Add director names
profiles = profiles.merge(
    names.drop_duplicates(subset=["nconst"]),
    on="nconst",
    how="inner"
)

profiles = profiles.dropna(
    subset=["primaryName"]
).reset_index(drop=True)

print("Number of director profiles:", len(profiles))

# 8. Prepare work information
title_lookup = (
    titles.drop_duplicates(subset=["tconst"])
    .set_index("tconst")[["primaryTitle", "genres"]]
    .to_dict("index")
)

# 9. Build TF-IDF model
print("Building TF-IDF model...")

vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b",
    lowercase=False,
    min_df=2,
    max_features=100000,
    sublinear_tf=True
)

director_matrix = vectorizer.fit_transform(
    profiles["feature_text"]
)

print("Director recommendation model is ready!")


# 10. Search for directors
def search_directors(query, limit=20):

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


# 11. Recommend similar directors
def recommend_directors(director_name, number=5):

    matches = profiles[
        profiles["primaryName"].str.lower()
        == director_name.strip().lower()
    ]

    if matches.empty:
        print("Director not found!")
        return pd.DataFrame()

    director_index = matches.index[0]

    similarities = (
        director_matrix[director_index] @ director_matrix.T
    ).toarray().flatten()

    similarities[director_index] = -1

    candidate_indices = np.argsort(similarities)[::-1][:number]

    recommendations = []

    selected_titles = set(
        profiles.iloc[director_index]["title_ids"]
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
            "Director": candidate["primaryName"],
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


# 12. Test the recommendation system
if __name__ == "__main__":

    test_director = "Woody Allen"

    print(f"\nSearching for {test_director}...")
    print(search_directors(test_director))

    print("\nSimilar directors:")

    result = recommend_directors(
        test_director,
        number=5
    )

    if not result.empty:
        print(result.to_string(index=False))
    else:
        print("No recommendations found.")

    print("\nAvailable directors:")
    print(profiles["primaryName"].head(20).to_string(index=False))
