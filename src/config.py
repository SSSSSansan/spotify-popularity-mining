from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "dataset.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"
for p in (DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
POPULARITY_THRESHOLD = 50
TARGET = "is_popular"
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
NUMERIC = AUDIO + ["duration_ms", "n_genres", "n_artists",
                   "energy_acoustic_diff", "vibe_score"]
BINARY = ["explicit", "mode"]
CATEGORICAL = ["key", "time_signature", "genre_family"]
LOG_COLS = ["duration_ms", "speechiness", "instrumentalness", "liveness"]
