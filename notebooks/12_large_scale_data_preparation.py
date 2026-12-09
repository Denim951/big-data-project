
import duckdb
import pandas as pd
import numpy as np
import joblib
import psutil
import time
from pathlib import Path

start_time = time.perf_counter()

print("=" * 60)
print("LARGE-SCALE SPOTIFY DATA PREPARATION")
print("=" * 60)

file_path = (
    r"C:\Users\shahr\Downloads"
    r"\spotify-huge-audio-features.parquet"
)

Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# System resources
memory = psutil.virtual_memory()
disk = psutil.disk_usage(str(Path.cwd()))

print("\nSYSTEM RESOURCES:")

print(
    f"Total RAM: "
    f"{memory.total / 1024**3:.2f} GB"
)

print(
    f"Available RAM: "
    f"{memory.available / 1024**3:.2f} GB"
)

print(
    f"Available disk space: "
    f"{disk.free / 1024**3:.2f} GB"
)

features = [
    "duration_ms",
    "tempo",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence"
]

# Configure DuckDB
con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")

con.execute("SET threads = 4")

print(
    "\nExtracting 1,000,000 unique tracks...",
    flush=True
)

extraction_start = time.perf_counter()

df = con.execute("""
    SELECT
        track_id,
        AVG(duration_ms) AS duration_ms,
        AVG(tempo) AS tempo,
        AVG(danceability) AS danceability,
        AVG(energy) AS energy,
        AVG(loudness) AS loudness,
        AVG(speechiness) AS speechiness,
        AVG(acousticness) AS acousticness,
        AVG(instrumentalness) AS instrumentalness,
        AVG(liveness) AS liveness,
        AVG(valence) AS valence

    FROM read_parquet(?)

    WHERE hash(track_id || '_42') % 30 = 0

    GROUP BY track_id

    ORDER BY
        hash(track_id || '_sample_42'),
        track_id

    LIMIT 1000000

""", [file_path]).df()

con.close()

extraction_time = (
    time.perf_counter() - extraction_start
)

print(f"\nExtracted records: {len(df):,}")

print(
    f"Unique tracks: "
    f"{df['track_id'].nunique():,}"
)

assert df["track_id"].is_unique

# Data cleaning
before_cleaning = len(df)

df[features] = df[features].replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=features
).copy()

print(
    f"Removed invalid records: "
    f"{before_cleaning - len(df):,}"
)

print(
    f"Zero-tempo records: "
    f"{(df['tempo'] == 0).sum():,}"
)

print(
    f"Tracks longer than 30 minutes: "
    f"{(df['duration_ms'] > 1800000).sum():,}"
)

# Log transformation
df["duration_log"] = np.log1p(
    df["duration_ms"]
)

# Save original audio features
df.to_parquet(
    "data/spotify_sample_1m.parquet",
    index=False
)

print("\nOriginal sample saved.")

# Standardization
scaled_features = [
    "duration_log",
    "tempo",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence"
]

# Reuse previously fitted scaler
scaler = joblib.load(
    "models/standard_scaler.pkl"
)

print(
    "\nApplying existing StandardScaler...",
    flush=True
)

scaling_start = time.perf_counter()

X_scaled = scaler.transform(
    df[scaled_features]
)

# Reduce memory consumption
X_scaled = X_scaled.astype(
    np.float32
)

assert np.isfinite(X_scaled).all()

scaling_time = (
    time.perf_counter() - scaling_start
)

scaled_df = pd.DataFrame(
    X_scaled,
    columns=scaled_features
)

scaled_df.insert(
    0,
    "track_id",
    df["track_id"].to_numpy()
)

print(
    f"Standardized matrix: "
    f"{X_scaled.shape}"
)

# Save one-million-track dataset
scaled_df.to_parquet(
    "data/spotify_scaled_1m.parquet",
    index=False
)

# Generate reproducible nested samples
rng = np.random.default_rng(42)

indices = rng.permutation(
    len(scaled_df)
)

sample_sizes = [
    100000,
    250000,
    500000
]

for size in sample_sizes:

    if size > len(scaled_df):
        continue

    sample = scaled_df.iloc[
        indices[:size]
    ].copy()

    output_path = (
        f"data/spotify_large_scaled_"
        f"{size}.parquet"
    )

    sample.to_parquet(
        output_path,
        index=False
    )

    print(
        f"Saved nested sample: "
        f"{size:,} tracks"
    )

# Data preparation statistics
print("\nLARGE-SCALE SAMPLE STATISTICS:")

print(
    df[features]
    .describe()
    .round(4)
    .to_string()
)

print("\nSTANDARDIZED FEATURE MEANS:")

print(
    scaled_df[scaled_features]
    .mean()
    .round(4)
    .to_string()
)

print("\nSTANDARDIZED FEATURE STANDARD DEVIATIONS:")

print(
    scaled_df[scaled_features]
    .std(ddof=0)
    .round(4)
    .to_string()
)

matrix_memory = (
    X_scaled.nbytes / 1024**2
)

print("\nMEMORY AND PERFORMANCE:")

print(
    f"Feature matrix memory: "
    f"{matrix_memory:.2f} MB"
)

print(
    f"Extraction time: "
    f"{extraction_time:.2f} seconds"
)

print(
    f"Standardization time: "
    f"{scaling_time:.2f} seconds"
)

elapsed_time = (
    time.perf_counter() - start_time
)

summary = pd.DataFrame([{
    "sample_size": len(df),
    "unique_tracks": df["track_id"].nunique(),
    "features": len(scaled_features),
    "matrix_memory_mb": matrix_memory,
    "extraction_seconds": extraction_time,
    "scaling_seconds": scaling_time,
    "total_seconds": elapsed_time
}])

summary.to_csv(
    "results/large_scale_preparation_metrics.csv",
    index=False
)

print("\nFILES GENERATED:")

print("data/spotify_sample_1m.parquet")

print("data/spotify_scaled_1m.parquet")

print("data/spotify_large_scaled_100000.parquet")

print("data/spotify_large_scaled_250000.parquet")

print("data/spotify_large_scaled_500000.parquet")

print("results/large_scale_preparation_metrics.csv")

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nLARGE-SCALE DATA PREPARATION COMPLETED")
