# 🎵 Spotify Music Discovery

A content-based song recommender that groups tracks by their audio features with K-Means, then suggests similar songs from the same cluster using cosine similarity. Includes a Streamlit web app.

## Features

- Search for a song and get 3–15 similar tracks
- Filter by same genre, one song per artist, and minimum popularity
- Explore each cluster's audio profile with a bar chart and random samples

## How it works

1. **Cleaning:** dropped rows with missing names and duplicate track IDs, then removed tracks with zero tempo (114,000 → 89,583 songs).
2. **Preprocessing:** clipped loudness at -30 dB, log-transformed the skewed features (speechiness, liveness, instrumentalness) and standardised 9 audio features.
3. **Clustering:** compared K from 2 to 15 using the elbow method and silhouette score, and chose K = 6.
4. **Recommendation:** ranked songs in the input song's cluster by cosine similarity.

## Results

| Cluster | Songs |
|---|---|
| Mixed Mid-Energy | 27,475 |
| Loud & Intense | 21,049 |
| Soft Vocal / Acoustic | 18,726 |
| Electronic / Instrumental | 10,890 |
| Quiet Classical / Ambient | 6,755 |
| Speech-Heavy | 4,688 |

Silhouette score by algorithm (6 clusters, 10,000-song sample):

| Algorithm | Silhouette |
|---|---|
| K-Means | 0.182 |
| Hierarchical (Ward) | 0.126 |
| Gaussian Mixture | 0.012 |

## Limitations

- The silhouette scores are low, so the clusters overlap. Audio features form a continuum rather than clearly separate groups.
- K = 6 is a trade-off for interpretable clusters; it does not have the highest silhouette score (K = 2 does).
- Recommendations use audio features only, not lyrics, language or listening history, so results can cross languages and genres.

## Run it locally

```bash
git clone https://github.com/Saad-Jamil7/spotify-music-discovery.git
cd spotify-music-discovery
pip install -r requirements.txt
streamlit run main/app.py
```

To rebuild the processed data, open `main/spotify.ipynb` and run all cells.

## Project structure

```
├── data/dataset.csv          # raw data
├── main/
│   ├── spotify.ipynb         # cleaning, EDA, clustering
│   ├── app.py                # Streamlit app
│   ├── songs.csv             # songs with cluster labels
│   └── scaled_features.csv   # standardised features
└── requirements.txt
```

## Dataset

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) by maharshipandya (114,000 tracks, 125 genres).

## Author

**Saad**, BS Computer Science, University of Karachi
