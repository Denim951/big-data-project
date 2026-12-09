
import pandas as pd
import numpy as np
import duckdb
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time
import json

from pathlib import Path

start_time = time.perf_counter()

print("=" * 65)
print("SPOTIFY FINAL RESEARCH RESULTS CONSOLIDATION")
print("=" * 65)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EXPECTED_ORIGINAL = 56_277_664
EXPECTED_UNIQUE = 39_283_820
TRAINING_SIZE = 5_000_000

final_dir = Path("final_results")
figure_dir = final_dir / "figures"
table_dir = final_dir / "tables"

for folder in [final_dir, figure_dir, table_dir]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.facecolor": "white"
})

GREEN = "#1DB954"
BLUE = "#3498DB"
ORANGE = "#E67E22"
RED = "#C0392B"

cluster_names = {
    0: "Energetic audio",
    1: "Speech-dominant audio",
    2: "Acoustic / instrumental"
}

# --------------------------------------------------
# 1. VERIFY ESSENTIAL FILES
# --------------------------------------------------

print("\nVERIFYING ESSENTIAL FILES...")

required_files = [
    "results/kmeans_optimal_k.csv",
    "results/kmeans_100k_metrics.csv",
    "results/ahc_metrics.csv",
    "results/cure_1000_metrics.csv",
    "results/cure_parameter_tuning.csv",
    "results/algorithm_comparison_1000.csv",
    "results/algorithm_ari_matrix.csv",
    "results/scalability_benchmark.csv",
    "results/scalability_ari.csv",
    "results/kmeans_5m_metrics.csv",
    "results/kmeans_5m_cluster_sizes.csv",
    "results/kmeans_5m_scaled_profiles.csv",
    "results/full_dataset_metrics.csv",
    "results/full_dataset_cluster_sizes.csv",
    "results/full_dataset_cluster_profiles.csv",
    "results/full_dataset_scaled_profiles.csv",
    "results/full_dataset_distribution_comparison.csv",
    "models/kmeans_5m.pkl",
    "models/standard_scaler.pkl",
    "data/spotify_all_unique_tracks.parquet",
    "data/spotify_full_cluster_assignments.parquet"
]

for filename in required_files:

    path = Path(filename)

    assert path.exists(), f"Missing file: {filename}"

    assert path.stat().st_size > 0, (
        f"Empty file: {filename}"
    )

    print(f"PASS: {filename}")

# --------------------------------------------------
# 2. CREATE FILE INVENTORY
# --------------------------------------------------

inventory = []

for folder in ["data", "results", "figures", "models"]:

    files = [
        p for p in Path(folder).iterdir()
        if p.is_file()
    ]

    print(f"\n{folder}: {len(files)} files")

    for path in files:

        inventory.append({
            "folder": folder,
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "size_mib": path.stat().st_size / 1024**2
        })

inventory_df = pd.DataFrame(inventory)

inventory_df.to_csv(
    table_dir / "project_file_inventory.csv",
    index=False
)

# --------------------------------------------------
# 3. VERIFY PARQUET DATASETS
# --------------------------------------------------

print("\nVERIFYING DATASET DIMENSIONS...")

datasets = {
    "data/spotify_sample_100k.parquet": 100_000,
    "data/spotify_sample_1m.parquet": 1_000_000,
    "data/spotify_sample_5m.parquet": 5_000_000,
    "data/spotify_all_unique_tracks.parquet":
        EXPECTED_UNIQUE,
    "data/spotify_full_cluster_assignments.parquet":
        EXPECTED_UNIQUE
}

for filename, expected in datasets.items():

    metadata = pq.ParquetFile(filename).metadata

    actual = metadata.num_rows

    assert actual == expected, (
        f"Unexpected row count in {filename}"
    )

    print(f"PASS: {filename}: {actual:,} rows")

# --------------------------------------------------
# 4. VERIFY FULL CLUSTER ASSIGNMENTS
# --------------------------------------------------

print("\nVALIDATING ALL CLUSTER ASSIGNMENTS...")

Path("duckdb_temp").mkdir(exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")
con.execute("SET temp_directory = 'duckdb_temp'")
con.execute("SET preserve_insertion_order = false")

assignment_path = (
    "data/spotify_full_cluster_assignments.parquet"
)

unique_path = (
    "data/spotify_all_unique_tracks.parquet"
)

try:

    verification = con.execute("""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT track_id) AS unique_tracks,
            COUNT(*) FILTER (
                WHERE track_id IS NULL
            ) AS missing_ids,
            COUNT(*) FILTER (
                WHERE cluster IS NULL
                OR cluster NOT IN (0, 1, 2)
            ) AS invalid_clusters
        FROM read_parquet(?)
    """, [assignment_path]).df()

    actual_sizes = con.execute("""
        SELECT
            cluster,
            COUNT(*) AS tracks
        FROM read_parquet(?)
        GROUP BY cluster
        ORDER BY cluster
    """, [assignment_path]).df()

    missing_assignments = con.execute("""
        SELECT COUNT(*)
        FROM read_parquet(?) AS u
        ANTI JOIN read_parquet(?) AS a
        ON u.track_id = a.track_id
    """, [unique_path, assignment_path]).fetchone()[0]

finally:

    con.close()

print(verification.to_string(index=False))

assert verification.loc[0, "total_rows"] == EXPECTED_UNIQUE

assert verification.loc[0, "unique_tracks"] == EXPECTED_UNIQUE

assert verification.loc[0, "missing_ids"] == 0

assert verification.loc[0, "invalid_clusters"] == 0

assert missing_assignments == 0

print(f"Missing assignments: {missing_assignments}")

actual_sizes["percentage"] = (
    actual_sizes["tracks"] / EXPECTED_UNIQUE * 100
)

actual_sizes["description"] = (
    actual_sizes["cluster"].map(cluster_names)
)

print("\nVERIFIED CLUSTER DISTRIBUTION:")

print(actual_sizes.to_string(index=False))

actual_sizes.to_csv(
    table_dir / "verified_cluster_distribution.csv",
    index=False
)

verification["missing_assignments"] = missing_assignments

verification.to_csv(
    table_dir / "dataset_integrity_verification.csv",
    index=False
)

# --------------------------------------------------
# 5. VERIFY TRAINED MODEL
# --------------------------------------------------

print("\nVERIFYING TRAINED MODEL...")

model = joblib.load("models/kmeans_5m.pkl")

scaler = joblib.load("models/standard_scaler.pkl")

assert model.n_clusters == 3
assert model.n_features_in_ == 10
assert scaler.n_features_in_ == 10

assert model.cluster_centers_.shape == (3, 10)

assert np.isfinite(model.cluster_centers_).all()

assert np.isfinite(scaler.mean_).all()

assert np.all(scaler.scale_ > 0)

print("Model verification: PASSED")
print(f"Clusters: {model.n_clusters}")
print(f"Features: {model.n_features_in_}")
print(f"Training iterations: {model.n_iter_}")

# --------------------------------------------------
# 6. LOAD RESEARCH RESULTS
# --------------------------------------------------

comparison = pd.read_csv(
    "results/algorithm_comparison_1000.csv"
)

scalability = pd.read_csv(
    "results/scalability_benchmark.csv"
)

five_million = pd.read_csv(
    "results/kmeans_5m_metrics.csv"
)

full_metrics = pd.read_csv(
    "results/full_dataset_metrics.csv"
)

profiles = pd.read_csv(
    "results/full_dataset_cluster_profiles.csv",
    index_col=0
)

scaled_profiles = pd.read_csv(
    "results/full_dataset_scaled_profiles.csv",
    index_col=0
)

distribution_comparison = pd.read_csv(
    "results/full_dataset_distribution_comparison.csv"
)

ari = pd.read_csv(
    "results/algorithm_ari_matrix.csv",
    index_col=0
)

cure_tuning = pd.read_csv(
    "results/cure_parameter_tuning.csv"
)

saved_sizes = pd.read_csv(
    "results/full_dataset_cluster_sizes.csv"
)

assert len(saved_sizes) == 3
assert saved_sizes["cluster"].is_unique

saved_sizes = saved_sizes.sort_values("cluster")

assert np.array_equal(
    saved_sizes["cluster"].to_numpy(),
    actual_sizes["cluster"].to_numpy()
)

assert np.array_equal(
    saved_sizes["tracks"].to_numpy(),
    actual_sizes["tracks"].to_numpy()
)

print("\nSaved cluster counts: VERIFIED")

# --------------------------------------------------
# 7. CONSOLIDATE K-MEANS SCALABILITY
# --------------------------------------------------

kmeans_scale = scalability[
    scalability["algorithm"] == "K-Means"
].copy()

combined_scale = pd.concat(
    [kmeans_scale, five_million],
    ignore_index=True,
    sort=False
)

combined_scale = combined_scale.sort_values(
    "sample_size"
)

combined_scale["tracks_per_second"] = (
    combined_scale["sample_size"]
    / combined_scale["training_seconds"]
)

combined_scale.to_csv(
    table_dir / "final_kmeans_scalability.csv",
    index=False
)

comparison.to_csv(
    table_dir / "final_algorithm_comparison.csv",
    index=False
)

full_metrics.to_csv(
    table_dir / "final_full_dataset_metrics.csv",
    index=False
)

profiles.to_csv(
    table_dir / "final_audio_profiles.csv"
)

print("\nFINAL K-MEANS SCALABILITY:")

print(combined_scale[
    [
        "sample_size",
        "silhouette",
        "davies_bouldin",
        "training_seconds",
        "tracks_per_second"
    ]
].round(4).to_string(index=False))

# --------------------------------------------------
# 8. FIGURE 1: DATASET PROCESSING
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

counts = [
    EXPECTED_ORIGINAL,
    EXPECTED_UNIQUE,
    TRAINING_SIZE
]

labels = [
    "Original records",
    "Unique tracks assigned",
    "Model training sample"
]

bars = ax.barh(
    labels,
    counts,
    color=[BLUE, GREEN, ORANGE]
)

for bar, value in zip(bars, counts):

    ax.text(
        value + 500_000,
        bar.get_y() + bar.get_height() / 2,
        f"{value:,}",
        va="center",
        fontweight="bold"
    )

ax.invert_yaxis()
ax.set_xlim(0, EXPECTED_ORIGINAL * 1.25)

ax.set_xlabel("Number of records or tracks")
ax.set_title("Spotify Dataset Processing and Coverage")

ax.ticklabel_format(
    style="plain",
    axis="x"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "01_dataset_processing.png"
)

plt.close(fig)

# --------------------------------------------------
# 9. FIGURE 2: ALGORITHM QUALITY
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

metrics = [
    ("silhouette", "Silhouette Score"),
    ("davies_bouldin", "Davies-Bouldin Index"),
    ("calinski_harabasz", "Calinski-Harabasz Score"),
    ("normalized_entropy", "Normalized Cluster Entropy")
]

colors = [GREEN, BLUE, ORANGE, RED]

for ax, (column, title) in zip(
    axes.flat, metrics
):

    bars = ax.bar(
        comparison["algorithm"],
        comparison[column],
        color=colors
    )

    ax.set_title(title)
    ax.tick_params(axis="x", rotation=15)

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    ax.margins(y=0.2)

fig.suptitle(
    "Controlled Algorithm Comparison: 1,000 Tracks",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "02_algorithm_quality.png"
)

plt.close(fig)

# --------------------------------------------------
# 10. FIGURE 3: CLUSTER IMBALANCE
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

bottom = np.zeros(len(comparison))

for column, color, label in [
    ("largest_cluster", GREEN, "Largest cluster"),
    ("middle_cluster", BLUE, "Middle cluster"),
    ("smallest_cluster", ORANGE, "Smallest cluster")
]:

    values = (
        comparison[column]
        / comparison["sample_size"] * 100
    )

    ax.bar(
        comparison["algorithm"],
        values,
        bottom=bottom,
        color=color,
        label=label
    )

    bottom += values.to_numpy()

ax.set_ylabel("Percentage of tracks")
ax.set_ylim(0, 105)

ax.set_title(
    "Cluster Balance Across Clustering Algorithms"
)

ax.legend(loc="upper center", ncol=3)

fig.tight_layout()

fig.savefig(
    figure_dir / "03_algorithm_cluster_balance.png"
)

plt.close(fig)

# --------------------------------------------------
# 11. FIGURE 4: TRAINING SCALABILITY
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    combined_scale["sample_size"],
    combined_scale["training_seconds"],
    marker="o",
    linewidth=2.5,
    color=GREEN
)

for _, row in combined_scale.iterrows():

    ax.annotate(
        f"{row['training_seconds']:.2f}s",
        (
            row["sample_size"],
            row["training_seconds"]
        ),
        xytext=(5, 8),
        textcoords="offset points"
    )

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Training dataset size")
ax.set_ylabel("Training time (seconds)")

ax.set_title(
    "K-Means Training Scalability"
)

ax.set_xticks([
    100_000,
    250_000,
    500_000,
    1_000_000,
    5_000_000
])

ax.set_xticklabels([
    "100K", "250K", "500K", "1M", "5M"
])

fig.tight_layout()

fig.savefig(
    figure_dir / "04_kmeans_training_scalability.png"
)

plt.close(fig)

# --------------------------------------------------
# 12. FIGURE 5: QUALITY STABILITY
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, metric, title, color in [
    (
        axes[0],
        "silhouette",
        "Silhouette Score",
        GREEN
    ),
    (
        axes[1],
        "davies_bouldin",
        "Davies-Bouldin Index",
        BLUE
    )
]:

    ax.plot(
        combined_scale["sample_size"],
        combined_scale[metric],
        marker="o",
        color=color,
        linewidth=2.5
    )

    ax.set_xscale("log")
    ax.set_xlabel("Training dataset size")
    ax.set_title(title)

    ax.set_xticks([
        100_000,
        250_000,
        500_000,
        1_000_000,
        5_000_000
    ])

    ax.set_xticklabels([
        "100K", "250K", "500K", "1M", "5M"
    ])

axes[0].set_ylim(0, 0.4)
axes[1].set_ylim(0, 2)

fig.suptitle(
    "Clustering Quality Across Dataset Sizes"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "05_quality_stability.png"
)

plt.close(fig)

# --------------------------------------------------
# 13. FIGURE 6: FULL DATASET DISTRIBUTION
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 8))

ax.pie(
    actual_sizes["tracks"],
    labels=actual_sizes["description"],
    colors=[GREEN, ORANGE, BLUE],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={
        "width": 0.38,
        "edgecolor": "white"
    }
)

ax.text(
    0, 0.05,
    "39.28M",
    ha="center",
    fontsize=28,
    fontweight="bold"
)

ax.text(
    0, -0.12,
    "Unique tracks",
    ha="center",
    fontsize=12
)

ax.set_title(
    "Full Spotify Dataset Audio Segmentation",
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "06_full_dataset_distribution.png"
)

plt.close(fig)

# --------------------------------------------------
# 14. FIGURE 7: AUDIO FEATURE HEATMAP
# --------------------------------------------------

heatmap_profiles = scaled_profiles.copy()

heatmap_profiles.index = [
    cluster_names[int(i)]
    for i in heatmap_profiles.index
]

fig, ax = plt.subplots(figsize=(14, 5))

sns.heatmap(
    heatmap_profiles,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
    ax=ax,
    cbar_kws={
        "label": "Standardized feature mean"
    }
)

ax.set_title(
    "Full Dataset Cluster Audio Characteristics"
)

ax.set_xlabel("Audio features")
ax.set_ylabel("Cluster")

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

fig.tight_layout()

fig.savefig(
    figure_dir / "07_full_dataset_audio_heatmap.png"
)

plt.close(fig)

# --------------------------------------------------
# 15. FIGURE 8: ALGORITHM AGREEMENT
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 7))

sns.heatmap(
    ari,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    square=True,
    ax=ax
)

ax.set_title(
    "Adjusted Rand Index: Algorithm Agreement"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "08_algorithm_agreement.png"
)

plt.close(fig)

# --------------------------------------------------
# 16. FIGURE 9: CURE PARAMETER SENSITIVITY
# --------------------------------------------------

pivot = cure_tuning.pivot(
    index="representatives",
    columns="compression",
    values="largest_share"
) * 100

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    pivot,
    annot=True,
    fmt=".2f",
    cmap="Reds",
    vmin=90,
    vmax=100,
    ax=ax,
    cbar_kws={
        "label": "Largest cluster (%)"
    }
)

ax.set_title(
    "CURE Parameter Sensitivity: Cluster Imbalance"
)

ax.set_xlabel("Compression factor")
ax.set_ylabel("Representative points")

fig.tight_layout()

fig.savefig(
    figure_dir / "09_cure_parameter_sensitivity.png"
)

plt.close(fig)

# --------------------------------------------------
# 17. FIGURE 10: SAMPLE VS FULL DATASET
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(3)
width = 0.35

distribution_comparison = (
    distribution_comparison.sort_values("cluster")
)

bars1 = ax.bar(
    x - width / 2,
    distribution_comparison["five_million_percentage"],
    width,
    label="5M training sample",
    color=BLUE
)

bars2 = ax.bar(
    x + width / 2,
    distribution_comparison["full_dataset_percentage"],
    width,
    label="39.28M full dataset",
    color=GREEN
)

ax.bar_label(bars1, fmt="%.2f%%", padding=3)
ax.bar_label(bars2, fmt="%.2f%%", padding=3)

ax.set_xticks(x)

ax.set_xticklabels([
    "Energetic",
    "Speech-dominant",
    "Acoustic / instrumental"
])

ax.set_ylabel("Percentage of tracks")
ax.set_ylim(0, 80)
ax.legend()

ax.set_title(
    "Training Sample vs. Full Dataset Distribution"
)

fig.tight_layout()

fig.savefig(
    figure_dir / "10_sample_vs_full_dataset.png"
)

plt.close(fig)

# --------------------------------------------------
# 18. FINAL RESEARCH SUMMARY
# --------------------------------------------------

duplicate_records = (
    EXPECTED_ORIGINAL - EXPECTED_UNIQUE
)

maximum_difference = float(
    distribution_comparison[
        "difference_percentage_points"
    ].abs().max()
)

summary = {
    "original_records": EXPECTED_ORIGINAL,
    "unique_tracks": EXPECTED_UNIQUE,
    "repeated_records_removed": duplicate_records,
    "duplicate_percentage":
        duplicate_records / EXPECTED_ORIGINAL * 100,
    "training_tracks": TRAINING_SIZE,
    "training_percentage":
        TRAINING_SIZE / EXPECTED_UNIQUE * 100,
    "tracks_assigned": EXPECTED_UNIQUE,
    "coverage_percentage": 100.0,
    "selected_algorithm": "K-Means",
    "number_of_clusters": 3,
    "audio_features": 10,
    "maximum_distribution_difference_pp":
        maximum_difference,
    "five_million_training_seconds":
        float(five_million.iloc[0]["training_seconds"]),
    "five_million_silhouette":
        float(five_million.iloc[0]["silhouette"]),
    "assignment_integrity_verified": True,
    "limitations": [
        "Full dataset was assigned using a model "
        "trained on five million tracks.",
        "Full dataset results include training tracks.",
        "Silhouette scores use sampled observations.",
        "Runtime measurements are single-run benchmarks.",
        "Cluster names are descriptive, not verified genres.",
        "CURE results depend on the tested configuration "
        "and Python implementation.",
        "MiniBatch K-Means was not exhaustively tuned."
    ]
}

with open(
    final_dir / "research_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("FINAL VERIFIED RESEARCH SUMMARY")
print("=" * 65)

print(f"Original records: {EXPECTED_ORIGINAL:,}")
print(f"Unique tracks: {EXPECTED_UNIQUE:,}")
print(f"Repeated records removed: {duplicate_records:,}")

print(
    f"Repeated record percentage: "
    f"{summary['duplicate_percentage']:.2f}%"
)

print(f"Training tracks: {TRAINING_SIZE:,}")
print(f"Tracks assigned: {EXPECTED_UNIQUE:,}")
print("Coverage: 100.00%")
print("Selected algorithm: K-Means")
print("Number of clusters: 3")

print(
    f"Maximum distribution difference: "
    f"{maximum_difference:.6f} percentage points"
)

print("Dataset integrity: PASSED")
print("Model integrity: PASSED")

print("\nFINAL OUTPUT FILES:")

for path in sorted(final_dir.rglob("*")):

    if path.is_file():

        print(path)

elapsed = time.perf_counter() - start_time

print(f"\nTotal execution time: {elapsed:.2f} seconds")

print("\nFINAL RESULTS CONSOLIDATION COMPLETED")
