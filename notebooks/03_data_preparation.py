
import duckdb
import pandas as pd
import numpy as np
import time
from pathlib import Path

start_time = time.perf_counter()

file_path = r"C:\Users\shahr\Downloads\spotify-huge-audio-features.parquet"

# Create output directory
Path("data").mkdir(exist_ok=True)

# Selected clustering features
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

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")

print("=" * 60)
print("SPOTIFY DATA PREPARATION")
print("=" * 60)

print("\nExtracting unique track sample...")

# Sample by track ID rather than individual rows.
# This prevents tracks with multiple artists
# from receiving a higher probability of selection.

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
    WHERE hash(track_id || '_42') % 300 = 0
    GROUP BY track_id
    ORDER BY hash(track_id || '_sample_42'), track_id
    LIMIT 100000
""", [file_path]).df()

con.close()

print(f"Sample records: {len(df):,}")
print(f"Unique tracks: {df['track_id'].nunique():,}")

# Remove missing and non-finite values
before_cleaning = len(df)

df[features] = df[features].replace(
    [np.inf, -np.inf], np.nan
)

df = df.dropna(subset=features).copy()

print(f"Removed invalid records: {before_cleaning - len(df):,}")

# Inspect potentially unusual values
print(f"Zero-tempo records: {(df['tempo'] == 0).sum():,}")

print(
    f"Tracks longer than 30 minutes: "
    f"{(df['duration_ms'] > 1800000).sum():,}"
)

# Log transformation of duration
df["duration_log"] = np.log1p(df["duration_ms"])

# Save reproducible master sample
output_path = "data/spotify_sample_100k.parquet"

df.to_parquet(output_path, index=False)

print("\nCLEANED SAMPLE STATISTICS:")
print(df[features].describe().round(4).to_string())

print(f"\nFinal sample dimensions: {df.shape}")
print(f"Saved to: {output_path}")

elapsed_time = time.perf_counter() - start_time

print(f"Execution time: {elapsed_time:.2f} seconds")
print("\nDATA PREPARATION COMPLETED")
