
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import psutil
import threading
import time
import gc

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from threadpoolctl import threadpool_limits

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY FIVE MILLION TRACK CLUSTERING")
print("=" * 60)

file_path = (
    r"C:\Users\shahr\Downloads"
    r"\spotify-huge-audio-features.parquet"
)

target_size = 5000000

Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("duckdb_temp").mkdir(exist_ok=True)

process = psutil.Process()

available_ram = (
    psutil.virtual_memory().available / 1024**3
)

print(f"\nAvailable RAM: {available_ram:.2f} GB")

if available_ram < 3:

    raise MemoryError(
        "Please close unnecessary applications "
        "before running this experiment."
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

# --------------------------------------------------
# EXTRACT FIVE MILLION UNIQUE TRACKS
# --------------------------------------------------

sample_path = "data/spotify_sample_5m.parquet"

if not Path(sample_path).exists():

    print(
        "\nExtracting five million unique tracks...",
        flush=True
    )

    extraction_start = time.perf_counter()

    con = duckdb.connect()

    con.execute("SET memory_limit = '2GB'")

    con.execute("SET threads = 4")

    con.execute(
        "SET temp_directory = 'duckdb_temp'"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    con.execute("""
        COPY (
            SELECT
                track_id,
                AVG(duration_ms) AS duration_ms,
                AVG(tempo) AS tempo,
                AVG(danceability) AS danceability,
                AVG(energy) AS energy,
                AVG(loudness) AS loudness,
                AVG(speechiness) AS speechiness,
                AVG(acousticness) AS acousticness,
                AVG(instrumentalness)
                    AS instrumentalness,
                AVG(liveness) AS liveness,
                AVG(valence) AS valence

            FROM read_parquet(?)

            WHERE hash(track_id || '_42') % 6 = 0

            GROUP BY track_id

            ORDER BY
                hash(track_id || '_sample_42'),
                track_id

            LIMIT 5000000

        ) TO 'data/spotify_sample_5m.parquet'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [file_path])

    con.close()

    extraction_time = (
        time.perf_counter() - extraction_start
    )

    print(
        f"Extraction time: "
        f"{extraction_time:.2f} seconds"
    )

else:

    extraction_time = np.nan

    print("\nUsing existing five-million-track file.")

# --------------------------------------------------
# MEMORY-EFFICIENT FEATURE LOADING
# --------------------------------------------------

print("\nLoading numerical features...", flush=True)

df = pd.read_parquet(
    sample_path,
    columns=features
)

print(f"Extracted tracks: {len(df):,}")

assert len(df) == target_size

# Clean invalid values
valid_mask = np.isfinite(
    df[features].to_numpy()
).all(axis=1)

valid_mask &= (
    df["duration_ms"].to_numpy() >= 0
)

removed = int((~valid_mask).sum())

if removed > 0:

    df = df.loc[valid_mask].copy()

print(f"Removed invalid records: {removed:,}")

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

# --------------------------------------------------
# STANDARDIZATION
# --------------------------------------------------

print("\nStandardizing features...", flush=True)

scaler = joblib.load(
    "models/standard_scaler.pkl"
)

X = np.ascontiguousarray(
    df[scaled_features].to_numpy(
        dtype=np.float32
    )
)

del df
gc.collect()

# Apply existing scaler in place
X -= scaler.mean_.astype(np.float32)

X /= scaler.scale_.astype(np.float32)

assert np.isfinite(X).all()

size = len(X)

print(f"Feature matrix: {X.shape}")

print(
    f"Matrix memory: "
    f"{X.nbytes / 1024**2:.2f} MB"
)

# --------------------------------------------------
# MEMORY MONITOR
# --------------------------------------------------

baseline = process.memory_info().rss

peak_memory = [baseline]

stop_event = threading.Event()

def monitor_memory():

    while not stop_event.is_set():

        current = process.memory_info().rss

        peak_memory[0] = max(
            peak_memory[0],
            current
        )

        stop_event.wait(0.01)

memory_thread = threading.Thread(
    target=monitor_memory,
    daemon=True
)

# --------------------------------------------------
# K-MEANS TRAINING
# --------------------------------------------------

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10,
    max_iter=300,
    algorithm="lloyd"
)

print("\nTraining K-means...", flush=True)

memory_thread.start()

try:

    with threadpool_limits(limits=4):

        model_start = time.perf_counter()

        model.fit(X)

        training_time = (
            time.perf_counter() - model_start
        )

finally:

    stop_event.set()

    memory_thread.join()

peak_memory[0] = max(
    peak_memory[0],
    process.memory_info().rss
)

peak_mb = peak_memory[0] / 1024**2

additional_mb = (
    peak_memory[0] - baseline
) / 1024**2

labels = model.labels_

assert len(np.unique(labels)) == 3

joblib.dump(
    model,
    "models/kmeans_5m.pkl"
)

print("\nModel successfully trained.")

# --------------------------------------------------
# CLUSTER EVALUATION
# --------------------------------------------------

print("\nEvaluating clustering...", flush=True)

rng = np.random.default_rng(42)

eval_indices = rng.choice(
    size,
    size=3000,
    replace=False
)

silhouette = silhouette_score(
    X[eval_indices],
    labels[eval_indices]
)

db_score = davies_bouldin_score(
    X,
    labels
)

ch_score = calinski_harabasz_score(
    X,
    labels
)

sizes = np.bincount(
    labels,
    minlength=3
)

probabilities = sizes / size

entropy = -np.sum(
    probabilities * np.log(probabilities)
) / np.log(3)

print("\nMODEL PERFORMANCE:")

print(f"Tracks clustered: {size:,}")

print(f"Silhouette Score: {silhouette:.4f}")

print(f"Davies-Bouldin Index: {db_score:.4f}")

print(f"Calinski-Harabasz Score: {ch_score:.4f}")

print(f"Normalized entropy: {entropy:.4f}")

print(f"WCSS: {model.inertia_:.4f}")

print(
    f"WCSS per track: "
    f"{model.inertia_ / size:.4f}"
)

print(
    f"Training time: "
    f"{training_time:.4f} seconds"
)

print(
    f"Training throughput: "
    f"{size / training_time:,.0f} tracks/sec"
)

print(f"Peak training RSS: {peak_mb:.2f} MB")

print(
    f"Additional training memory: "
    f"{additional_mb:.2f} MB"
)

print(f"Iterations: {model.n_iter_}")

# --------------------------------------------------
# CLUSTER DISTRIBUTION
# --------------------------------------------------

print("\nCLUSTER DISTRIBUTION:")

for cluster_id, count in enumerate(sizes):

    print(
        f"Cluster {cluster_id}: "
        f"{count:,} tracks "
        f"({count / size:.2%})"
    )

# Save metrics
metrics = pd.DataFrame([{
    "algorithm": "K-Means",
    "sample_size": size,
    "k": 3,
    "silhouette": silhouette,
    "davies_bouldin": db_score,
    "calinski_harabasz": ch_score,
    "normalized_entropy": entropy,
    "wcss": float(model.inertia_),
    "wcss_per_track": float(model.inertia_) / size,
    "training_seconds": training_time,
    "tracks_per_second": size / training_time,
    "peak_rss_mb": peak_mb,
    "additional_memory_mb": additional_mb,
    "matrix_memory_mb": X.nbytes / 1024**2,
    "extraction_seconds": extraction_time,
    "iterations": model.n_iter_
}])

metrics.to_csv(
    "results/kmeans_5m_metrics.csv",
    index=False
)

distribution = pd.DataFrame({
    "cluster": np.arange(3),
    "tracks": sizes,
    "percentage": probabilities * 100
})

distribution.to_csv(
    "results/kmeans_5m_cluster_sizes.csv",
    index=False
)

# --------------------------------------------------
# CLUSTER FEATURE PROFILES
# --------------------------------------------------

scaled_profiles = pd.DataFrame(
    model.cluster_centers_,
    columns=scaled_features
)

scaled_profiles.index.name = "cluster"

scaled_profiles.to_csv(
    "results/kmeans_5m_scaled_profiles.csv"
)

print("\nSTANDARDIZED CLUSTER PROFILES:")

print(
    scaled_profiles.T.round(4).to_string()
)

# --------------------------------------------------
# PCA VISUALIZATION
# --------------------------------------------------

print("\nGenerating visualizations...", flush=True)

plot_indices = rng.choice(
    size,
    size=20000,
    replace=False
)

X_plot = X[plot_indices]

plot_labels = labels[plot_indices]

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_plot)

print(
    f"PCA explained variance: "
    f"{pca.explained_variance_ratio_.sum():.2%}"
)

colors = [
    "#1DB954",
    "#3498DB",
    "#E67E22"
]

plt.figure(figsize=(11, 8))

for cluster_id in range(3):

    mask = plot_labels == cluster_id

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        s=10,
        alpha=0.35,
        color=colors[cluster_id],
        label=f"Cluster {cluster_id}"
    )

plt.title(
    "K-Means Clustering: Five Million Spotify Tracks"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()

plt.savefig(
    "figures/kmeans_5m_pca.png",
    dpi=300
)

plt.close()

# Feature heatmap
plt.figure(figsize=(13, 5))

sns.heatmap(
    scaled_profiles,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5
)

plt.title(
    "Five Million Track Cluster Center Profiles"
)

plt.xlabel("Audio Features")
plt.ylabel("Cluster")
plt.tight_layout()

plt.savefig(
    "figures/kmeans_5m_heatmap.png",
    dpi=300
)

plt.close()

# Distribution chart
plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["Cluster 0", "Cluster 1", "Cluster 2"],
    sizes,
    color=colors
)

for bar in bars:

    height = bar.get_height()

    plt.annotate(
        f"{int(height):,}",
        (
            bar.get_x() + bar.get_width() / 2,
            height
        ),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center"
    )

plt.title("Five Million Track Cluster Distribution")
plt.ylabel("Number of Tracks")
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    "figures/kmeans_5m_distribution.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# SAVE TRACK ASSIGNMENTS
# --------------------------------------------------

del X
del X_plot
gc.collect()

print("\nSaving track assignments...", flush=True)

track_ids = pd.read_parquet(
    sample_path,
    columns=["track_id"]
)

if removed > 0:

    track_ids = track_ids.loc[
        valid_mask
    ].copy()

track_ids["cluster"] = labels

track_ids.to_parquet(
    "data/spotify_kmeans_clustered_5m.parquet",
    index=False
)

elapsed_time = time.perf_counter() - start_time

print("\nFILES GENERATED:")

print("data/spotify_sample_5m.parquet")

print("data/spotify_kmeans_clustered_5m.parquet")

print("models/kmeans_5m.pkl")

print("results/kmeans_5m_metrics.csv")

print("results/kmeans_5m_cluster_sizes.csv")

print("results/kmeans_5m_scaled_profiles.csv")

print("figures/kmeans_5m_pca.png")

print("figures/kmeans_5m_heatmap.png")

print("figures/kmeans_5m_distribution.png")

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nFIVE MILLION TRACK CLUSTERING COMPLETED")
