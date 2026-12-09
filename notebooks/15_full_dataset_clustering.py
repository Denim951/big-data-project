
import duckdb
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import psutil
import time
import gc

from pathlib import Path
from threadpoolctl import threadpool_limits

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY FULL DATASET CLUSTER ASSIGNMENT")
print("=" * 60)

file_path = (
    r"C:\Users\shahr\Downloads"
    r"\spotify-huge-audio-features.parquet"
)

expected_tracks = 39283820
batch_size = 250000

Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
Path("duckdb_temp").mkdir(exist_ok=True)

available_ram = (
    psutil.virtual_memory().available / 1024**3
)

free_disk = (
    psutil.disk_usage(str(Path.cwd())).free
    / 1024**3
)

print(f"\nAvailable RAM: {available_ram:.2f} GB")
print(f"Available disk: {free_disk:.2f} GB")
print(f"Batch size: {batch_size:,}")

if available_ram < 3:

    raise MemoryError(
        "Close unnecessary applications first."
    )

if free_disk < 30:

    raise RuntimeError(
        "At least 30 GB free disk is recommended."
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
# LOAD EXISTING MODEL AND SCALER
# --------------------------------------------------

print("\nLoading trained model...")

model = joblib.load(
    "models/kmeans_5m.pkl"
)

scaler = joblib.load(
    "models/standard_scaler.pkl"
)

assert model.n_clusters == 3
assert model.n_features_in_ == 10

print("Model training dataset: 5,000,000 tracks")
print("Number of clusters: 3")

# --------------------------------------------------
# DEDUPLICATE ENTIRE DATASET
# --------------------------------------------------

unique_path = Path(
    "data/spotify_all_unique_tracks.parquet"
)

temporary_path = Path(
    "data/spotify_all_unique_tracks.tmp.parquet"
)

deduplication_time = np.nan

if not unique_path.exists():

    print(
        "\nDeduplicating entire Spotify dataset...",
        flush=True
    )

    dedup_start = time.perf_counter()

    con = duckdb.connect()

    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 4")

    con.execute(
        "SET temp_directory = 'duckdb_temp'"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    if temporary_path.exists():
        temporary_path.unlink()

    try:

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

                GROUP BY track_id

            ) TO
            'data/spotify_all_unique_tracks.tmp.parquet'

            (
                FORMAT PARQUET,
                COMPRESSION ZSTD
            )

        """, [file_path])

    finally:

        con.close()

    # Validate before accepting completed file
    metadata = pq.ParquetFile(
        temporary_path
    ).metadata

    assert metadata.num_rows == expected_tracks

    temporary_path.replace(unique_path)

    deduplication_time = (
        time.perf_counter() - dedup_start
    )

    print(
        f"Deduplication time: "
        f"{deduplication_time:.2f} seconds"
    )

else:

    print(
        "\nUsing existing deduplicated dataset."
    )

parquet_file = pq.ParquetFile(unique_path)

total_tracks = parquet_file.metadata.num_rows

print(f"\nUnique tracks: {total_tracks:,}")

assert total_tracks == expected_tracks

# --------------------------------------------------
# INITIALIZE BATCH PROCESSING
# --------------------------------------------------

cluster_counts = np.zeros(
    3, dtype=np.int64
)

feature_sums = np.zeros(
    (3, 10), dtype=np.float64
)

scaled_sums = np.zeros(
    (3, 10), dtype=np.float64
)

cluster_wcss = np.zeros(
    3, dtype=np.float64
)

processed = 0
invalid_records = 0
batch_number = 0
prediction_seconds = 0.0

schema = pa.schema([
    ("track_id", pa.string()),
    ("cluster", pa.int8())
])

output_path = Path(
    "data/spotify_full_cluster_assignments.parquet"
)

temp_output = Path(
    "data/spotify_full_cluster_assignments.tmp.parquet"
)

if temp_output.exists():
    temp_output.unlink()

scaler_mean = scaler.mean_.astype(
    np.float32
)

scaler_scale = scaler.scale_.astype(
    np.float32
)

batch_start = time.perf_counter()

print(
    "\nStarting full-dataset batch prediction...",
    flush=True
)

# --------------------------------------------------
# PROCESS EVERY UNIQUE TRACK
# --------------------------------------------------

with pq.ParquetWriter(
    temp_output,
    schema,
    compression="zstd"
) as writer:

    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=["track_id"] + features
    ):

        batch_number += 1

        df = batch.to_pandas()

        raw = df[features].to_numpy(
            dtype=np.float64
        )

        valid = np.isfinite(raw).all(axis=1)

        valid &= raw[:, 0] >= 0

        invalid_records += int(
            (~valid).sum()
        )

        if not valid.all():

            df = df.loc[valid].copy()

            raw = raw[valid]

        if len(raw) == 0:
            continue

        # Preserve raw values for feature profiles
        X = np.array(
            raw,
            dtype=np.float32,
            order="C",
            copy=True
        )

        X[:, 0] = np.log1p(raw[:, 0])

        X -= scaler_mean
        X /= scaler_scale

        assert np.isfinite(X).all()

        # Predict cluster assignments
        predict_start = time.perf_counter()

        with threadpool_limits(limits=4):

            labels = model.predict(X)

        prediction_seconds += (
            time.perf_counter() - predict_start
        )

        # Accumulate exact cluster statistics
        for cluster_id in range(3):

            mask = labels == cluster_id

            count = int(mask.sum())

            cluster_counts[cluster_id] += count

            if count > 0:

                feature_sums[cluster_id] += (
                    raw[mask].sum(
                        axis=0,
                        dtype=np.float64
                    )
                )

                scaled_sums[cluster_id] += (
                    X[mask].sum(
                        axis=0,
                        dtype=np.float64
                    )
                )

                differences = (
                    X[mask]
                    - model.cluster_centers_[cluster_id]
                )

                cluster_wcss[cluster_id] += (
                    np.sum(
                        differences ** 2,
                        dtype=np.float64
                    )
                )

        # Save batch assignments directly to disk
        table = pa.Table.from_arrays(
            [
                pa.array(
                    df["track_id"],
                    type=pa.string()
                ),
                pa.array(
                    labels.astype(np.int8),
                    type=pa.int8()
                )
            ],
            schema=schema
        )

        writer.write_table(table)

        processed += len(df)

        # Progress report
        if (
            batch_number % 10 == 0
            or processed + invalid_records
            == total_tracks
        ):

            elapsed = (
                time.perf_counter() - batch_start
            )

            completed = (
                processed + invalid_records
            )

            percentage = (
                completed / total_tracks * 100
            )

            rate = completed / elapsed

            remaining = (
                total_tracks - completed
            ) / rate

            rss = (
                psutil.Process().memory_info().rss
                / 1024**2
            )

            print(
                f"Batch {batch_number:03d} | "
                f"{completed:,}/{total_tracks:,} | "
                f"{percentage:.2f}% | "
                f"RAM: {rss:.0f} MB | "
                f"ETA: {remaining:.1f}s",
                flush=True
            )

        del df, raw, X, labels, table

        if batch_number % 10 == 0:

            gc.collect()

# --------------------------------------------------
# VALIDATE COMPLETED OUTPUT
# --------------------------------------------------

assert processed + invalid_records == total_tracks

assert cluster_counts.sum() == processed

assert np.all(cluster_counts > 0)

output_rows = pq.ParquetFile(
    temp_output
).metadata.num_rows

assert output_rows == processed

temp_output.replace(output_path)

batch_processing_time = (
    time.perf_counter() - batch_start
)

# --------------------------------------------------
# FINAL CLUSTER STATISTICS
# --------------------------------------------------

probabilities = cluster_counts / processed

entropy = -np.sum(
    probabilities * np.log(probabilities)
) / np.log(3)

total_wcss = cluster_wcss.sum()

print("\n" + "=" * 60)
print("FULL DATASET CLUSTERING RESULTS")
print("=" * 60)

print(f"\nUnique tracks: {total_tracks:,}")

print(f"Tracks assigned: {processed:,}")

print(f"Invalid records: {invalid_records:,}")

print(f"Batches processed: {batch_number}")

print(
    f"Coverage: "
    f"{processed / total_tracks:.4%}"
)

print(f"Normalized entropy: {entropy:.4f}")

print(f"Total WCSS: {total_wcss:.4f}")

print(
    f"WCSS per track: "
    f"{total_wcss / processed:.4f}"
)

print(
    f"Prediction-only time: "
    f"{prediction_seconds:.2f} seconds"
)

print(
    f"Batch processing time: "
    f"{batch_processing_time:.2f} seconds"
)

print(
    f"End-to-end batch throughput: "
    f"{processed / batch_processing_time:,.0f}"
    f" tracks/sec"
)

# --------------------------------------------------
# CLUSTER DISTRIBUTION
# --------------------------------------------------

print("\nCLUSTER DISTRIBUTION:")

for cluster_id, count in enumerate(
    cluster_counts
):

    print(
        f"Cluster {cluster_id}: "
        f"{count:,} tracks "
        f"({count / processed:.2%})"
    )

distribution = pd.DataFrame({
    "cluster": np.arange(3),
    "tracks": cluster_counts,
    "percentage": probabilities * 100
})

distribution.to_csv(
    "results/full_dataset_cluster_sizes.csv",
    index=False
)

# --------------------------------------------------
# ACTUAL FULL-DATASET FEATURE PROFILES
# --------------------------------------------------

profiles = pd.DataFrame(
    feature_sums / cluster_counts[:, None],
    columns=features
)

profiles.index.name = "cluster"

scaled_profiles = pd.DataFrame(
    scaled_sums / cluster_counts[:, None],
    columns=scaled_features
)

scaled_profiles.index.name = "cluster"

print("\nFULL DATASET AUDIO PROFILES:")

print(
    profiles.T.round(4).to_string()
)

print("\nSTANDARDIZED AUDIO PROFILES:")

print(
    scaled_profiles.T.round(4).to_string()
)

profiles.to_csv(
    "results/full_dataset_cluster_profiles.csv"
)

scaled_profiles.to_csv(
    "results/full_dataset_scaled_profiles.csv"
)

# --------------------------------------------------
# COMPARE WITH FIVE-MILLION-TRACK MODEL
# --------------------------------------------------

original_distribution = pd.read_csv(
    "results/kmeans_5m_cluster_sizes.csv"
)

comparison = original_distribution[
    ["cluster", "percentage"]
].rename(
    columns={
        "percentage": "five_million_percentage"
    }
)

comparison = comparison.merge(
    distribution[
        ["cluster", "percentage"]
    ].rename(
        columns={
            "percentage": "full_dataset_percentage"
        }
    ),
    on="cluster",
    validate="one_to_one"
)

comparison["difference_percentage_points"] = (
    comparison["full_dataset_percentage"]
    - comparison["five_million_percentage"]
)

print("\nCLUSTER DISTRIBUTION COMPARISON:")

print(
    comparison.round(4).to_string(index=False)
)

comparison.to_csv(
    "results/full_dataset_distribution_comparison.csv",
    index=False
)

# --------------------------------------------------
# VISUALIZATIONS
# --------------------------------------------------

colors = [
    "#1DB954",
    "#E67E22",
    "#3498DB"
]

plt.figure(figsize=(9, 8))

plt.pie(
    cluster_counts,
    labels=["Cluster 0", "Cluster 1", "Cluster 2"],
    autopct="%1.2f%%",
    colors=colors,
    wedgeprops={"width": 0.42}
)

plt.title(
    "Full Spotify Dataset Cluster Distribution"
)

plt.tight_layout()

plt.savefig(
    "figures/full_dataset_distribution.png",
    dpi=300
)

plt.close()

# Full dataset feature heatmap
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
    "Full Spotify Dataset Audio Cluster Profiles"
)

plt.xlabel("Audio Features")
plt.ylabel("Cluster")
plt.tight_layout()

plt.savefig(
    "figures/full_dataset_heatmap.png",
    dpi=300
)

plt.close()

# Compare sample and full dataset distributions
ax = comparison.set_index("cluster")[
    [
        "five_million_percentage",
        "full_dataset_percentage"
    ]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#1DB954", "#3498DB"]
)

ax.set_title(
    "Five Million Sample vs. Full Dataset"
)

ax.set_ylabel("Percentage of Tracks")
ax.set_xlabel("Cluster")
ax.legend(["5M Training Sample", "Full Dataset"])

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "figures/full_dataset_sample_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# SAVE FINAL METRICS
# --------------------------------------------------

elapsed_time = time.perf_counter() - start_time

metrics = pd.DataFrame([{
    "algorithm": "K-Means Batch Prediction",
    "training_sample_size": 5000000,
    "total_unique_tracks": total_tracks,
    "assigned_tracks": processed,
    "invalid_records": invalid_records,
    "coverage": processed / total_tracks,
    "features": 10,
    "clusters": 3,
    "batch_size": batch_size,
    "batches": batch_number,
    "normalized_entropy": entropy,
    "wcss": total_wcss,
    "wcss_per_track": total_wcss / processed,
    "deduplication_seconds": deduplication_time,
    "prediction_seconds": prediction_seconds,
    "batch_processing_seconds": batch_processing_time,
    "tracks_per_second":
        processed / batch_processing_time,
    "total_seconds": elapsed_time
}])

metrics.to_csv(
    "results/full_dataset_metrics.csv",
    index=False
)

print("\nFILES GENERATED:")

print("data/spotify_all_unique_tracks.parquet")
print("data/spotify_full_cluster_assignments.parquet")
print("results/full_dataset_metrics.csv")
print("results/full_dataset_cluster_sizes.csv")
print("results/full_dataset_cluster_profiles.csv")
print("results/full_dataset_scaled_profiles.csv")
print("results/full_dataset_distribution_comparison.csv")
print("figures/full_dataset_distribution.png")
print("figures/full_dataset_heatmap.png")
print("figures/full_dataset_sample_comparison.png")

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nFULL DATASET CLUSTER ASSIGNMENT COMPLETED")
