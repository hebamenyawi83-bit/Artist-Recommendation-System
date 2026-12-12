
import pandas as pd

# Load artists dataset
df = pd.read_csv(
    "artists.csv",
    usecols=[
        "artist_lastfm",
        "tags_lastfm",
        "ambiguous_artist",
        "listeners_lastfm"
    ],
    encoding="utf-8-sig",
    dtype="string",
    low_memory=False
)

# Remove missing values
df = df.dropna(subset=["artist_lastfm", "tags_lastfm"])

# Remove ambiguous artists
df = df[df["ambiguous_artist"].str.lower() == "false"]

# Clean text
df["artist_lastfm"] = df["artist_lastfm"].str.strip()
df["tags_lastfm"] = df["tags_lastfm"].str.lower().str.strip()

# Remove non-musical tags
unwanted_tags = {
    "seen live", "favorites", "favourites",
    "love", "awesome", "overrated",
    "want to see live", "beautiful",
    "genius", "amazing", "legend",
    "chill", "relax", "favorite", "favourite"
}

def clean_tags(tags):
    tag_list = tags.split(";")

    cleaned = [
        tag.strip()
        for tag in tag_list
        if tag.strip() not in unwanted_tags
    ]

    return "; ".join(cleaned)

df["tags_lastfm"] = df["tags_lastfm"].apply(clean_tags)


# Remove empty values
df = df[
    (df["artist_lastfm"] != "") &
    (df["tags_lastfm"] != "")
]

# Convert listeners to numbers
df["listeners_lastfm"] = pd.to_numeric(
    df["listeners_lastfm"],
    errors="coerce"
).fillna(0)

# Remove duplicate artist names
df = df.drop_duplicates(
    subset=["artist_lastfm"],
    keep="first"
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Number of artists:", len(df))
print("\nFirst 5 artists:")
print(df[["artist_lastfm", "tags_lastfm"]].head())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# Convert music tags into numerical features
vectorizer = TfidfVectorizer(
    tokenizer=str.split,
    token_pattern=None,
    lowercase=False,
    min_df=3,
    max_features=50000
)

artist_matrix = vectorizer.fit_transform(df["tags_lastfm"])

print("\nTF-IDF completed!")

# Build similarity model
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6,
    n_jobs=-1
)

model.fit(artist_matrix)

print("Similarity model is ready!")


# Function to recommend similar singers
def recommend_singers(artist_name, number=5):

    matches = df[
        df["artist_lastfm"].str.lower() == artist_name.lower()
    ]

    if matches.empty:
        print("Artist not found!")
        return

    artist_index = matches.index[0]

    distances, indices = model.kneighbors(
        artist_matrix[artist_index],
        n_neighbors=number + 1
    )

    recommendations = []

    for distance, index in zip(distances[0], indices[0]):

        if index == artist_index:
            continue

        recommendations.append({
            "Artist": df.iloc[index]["artist_lastfm"],
            "Similarity": round((1 - distance) * 100, 2)
        })

    return pd.DataFrame(recommendations)


# Test the recommendation system
print("\nSimilar artists to Coldplay:")
print(recommend_singers("Coldplay"))
print("\nSimilar artists to Rihanna:")
print(recommend_singers("Rihanna"))

print("\nSimilar artists to Eminem:")
print(recommend_singers("Eminem"))

print("\nSimilar artists to Queen:")
print(recommend_singers("Queen"))

# Search artists by name
def search_artists(query, limit=10):

    query = query.strip().lower()

    if not query:
        return []

    results = df[
        df["artist_lastfm"].str.lower().str.contains(
            query,
            regex=False,
            na=False
        )
    ]

    return results["artist_lastfm"].head(limit).tolist()


print("\nSearch test:")
print(search_artists("cold"))

