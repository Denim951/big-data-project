
import pandas as pd
import numpy as np
import joblib
import time

from sklearn.preprocessing import StandardScaler
from pathlib import Path

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY FEATURE STANDARDIZATION")
print("=" * 60)

# Load prepared dataset
df = pd.read_parquet(
    "data/spotify_sample_100k.parquet"
)

# Select final clustering features
features = [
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

X = df[features].copy()

print(f"\nOriginal dimensions: {X.shape}")

# Verify numerical validity
assert np.isfinite(X.to_numpy()).all()

# Standardize features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Convert standardized data into DataFrame
scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

# Preserve track IDs
scaled_df.insert(
    0, "track_id", df["track_id"].to_numpy()
)

print("\nSTANDARDIZED FEATURE MEANS:")
print(scaled_df[features].mean().round(6))

print("\nSTANDARDIZED FEATURE STANDARD DEVIATIONS:")
print(scaled_df[features].std(ddof=0).round(6))

# Create output folders
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# Save standardized dataset
scaled_df.to_parquet(
    "data/spotify_scaled_100k.parquet",
    index=False
)

# Save fitted scaler
joblib.dump(
    scaler,
    "models/standard_scaler.pkl"
)

# Generate reproducible nested samples
rng = np.random.default_rng(42)
indices = rng.permutation(len(scaled_df))

for size in [1000, 5000, 10000]:

    sample = scaled_df.iloc[
        indices[:size]
    ].copy()

    sample.to_parquet(
        f"data/spotify_scaled_{size}.parquet",
        index=False
    )

    print(f"\nSaved sample: {size:,} tracks")

print(f"\nFinal feature matrix: {X_scaled.shape}")

print("\nSaved standardized dataset:")
print("data/spotify_scaled_100k.parquet")

print("\nSaved scaler:")
print("models/standard_scaler.pkl")

elapsed_time = time.perf_counter() - start_time

print(f"\nExecution time: {elapsed_time:.2f} seconds")

print("\nFEATURE STANDARDIZATION COMPLETED")
