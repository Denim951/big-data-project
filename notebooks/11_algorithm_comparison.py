
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

start_time = time.perf_counter()

print("=" * 60)
print("CONTROLLED CLUSTERING ALGORITHM COMPARISON")
print("=" * 60)

# Load identical dataset for every algorithm
size = 1000

df = pd.read_parquet(
    "data/spotify_scaled_1000.parquet"
)

features = df.columns.drop("track_id").tolist()

X = df[features].to_numpy()

print(f"\nDataset dimensions: {X.shape}")

# Store results and assignments
results = []

assignments = df[["track_id"]].copy()

# --------------------------------------------------
# K-MEANS
# --------------------------------------------------

print("\nTRAINING K-MEANS...")

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10,
    max_iter=300
)

model_start = time.perf_counter()

kmeans_labels = model.fit_predict(X)

kmeans_runtime = (
    time.perf_counter() - model_start
)

assignments["K-Means"] = kmeans_labels

# --------------------------------------------------
# LOAD PREVIOUS CLUSTER ASSIGNMENTS
# --------------------------------------------------

def load_labels(path):

    saved = pd.read_parquet(path)

    assert saved["track_id"].is_unique

    assert len(saved) == len(df)

    matched = df[["track_id"]].merge(
        saved[["track_id", "cluster"]],
        on="track_id",
        how="left",
        validate="one_to_one"
    )

    assert matched["cluster"].notna().all()

    assert len(matched) == len(df)

    return matched["cluster"].to_numpy(
        dtype=int
    )


assignments["AHC"] = load_labels(
    "data/spotify_ahc_1000.parquet"
)

assignments["CURE"] = load_labels(
    "data/spotify_cure_1000.parquet"
)

assignments["CURE Tuned"] = load_labels(
    "data/cure_r5_c0_8_1000.parquet"
)

print("\nAll algorithm assignments loaded.")

print("Track IDs successfully matched.")

# --------------------------------------------------
# LOAD PREVIOUS TRAINING TIMES
# --------------------------------------------------

ahc_metrics = pd.read_csv(
    "results/ahc_metrics.csv"
)

ahc_runtime = float(
    ahc_metrics.loc[
        ahc_metrics["sample_size"] == 1000,
        "training_seconds"
    ].iloc[0]
)

cure_metrics = pd.read_csv(
    "results/cure_1000_metrics.csv"
)

cure_runtime = float(
    cure_metrics["training_seconds"].iloc[0]
)

tuning_metrics = pd.read_csv(
    "results/cure_parameter_tuning.csv"
)

tuned_row = tuning_metrics.loc[
    (tuning_metrics["representatives"] == 5)
    & np.isclose(
        tuning_metrics["compression"], 0.8
    )
].iloc[0]

tuned_runtime = float(
    tuned_row["training_seconds"]
)

runtimes = {
    "K-Means": kmeans_runtime,
    "AHC": ahc_runtime,
    "CURE": cure_runtime,
    "CURE Tuned": tuned_runtime
}

algorithms = list(runtimes.keys())

# --------------------------------------------------
# EVALUATE EVERY ALGORITHM
# --------------------------------------------------

for algorithm in algorithms:

    labels = assignments[
        algorithm
    ].to_numpy()

    assert len(np.unique(labels)) == 3

    _, sizes = np.unique(
        labels,
        return_counts=True
    )

    probabilities = sizes / len(X)

    entropy = -np.sum(
        probabilities * np.log(probabilities)
    ) / np.log(3)

    silhouette = silhouette_score(
        X, labels
    )

    db_score = davies_bouldin_score(
        X, labels
    )

    ch_score = calinski_harabasz_score(
        X, labels
    )

    sorted_sizes = sorted(
        sizes, reverse=True
    )

    results.append({
        "algorithm": algorithm,
        "sample_size": len(X),
        "k": 3,
        "silhouette": silhouette,
        "davies_bouldin": db_score,
        "calinski_harabasz": ch_score,
        "normalized_entropy": entropy,
        "largest_cluster": sorted_sizes[0],
        "middle_cluster": sorted_sizes[1],
        "smallest_cluster": sorted_sizes[2],
        "largest_share": sizes.max() / len(X),
        "smallest_share": sizes.min() / len(X),
        "training_seconds": runtimes[algorithm]
    })

    print("\n" + "-" * 50)

    print(f"ALGORITHM: {algorithm}")

    print(f"Silhouette: {silhouette:.4f}")

    print(f"Davies-Bouldin: {db_score:.4f}")

    print(f"Calinski-Harabasz: {ch_score:.4f}")

    print(f"Normalized entropy: {entropy:.4f}")

    print(f"Cluster sizes: {sorted_sizes}")

    print(
        f"Largest cluster: "
        f"{sizes.max() / len(X):.2%}"
    )

    print(
        f"Training time: "
        f"{runtimes[algorithm]:.4f} seconds"
    )

# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/algorithm_comparison_1000.csv",
    index=False
)

assignments.to_parquet(
    "data/algorithm_assignments_1000.parquet",
    index=False
)

# --------------------------------------------------
# ADJUSTED RAND INDEX
# --------------------------------------------------

ari_matrix = pd.DataFrame(
    index=algorithms,
    columns=algorithms,
    dtype=float
)

for algorithm_a in algorithms:

    for algorithm_b in algorithms:

        ari_matrix.loc[
            algorithm_a,
            algorithm_b
        ] = adjusted_rand_score(
            assignments[algorithm_a],
            assignments[algorithm_b]
        )

print("\nADJUSTED RAND INDEX MATRIX:")

print(ari_matrix.round(4).to_string())

ari_matrix.to_csv(
    "results/algorithm_ari_matrix.csv"
)

# ARI heatmap
plt.figure(figsize=(9, 7))

sns.heatmap(
    ari_matrix,
    annot=True,
    fmt=".4f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title("Clustering Algorithm Agreement (ARI)")

plt.tight_layout()

plt.savefig(
    "figures/algorithm_ari_heatmap.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# PERFORMANCE COMPARISON GRAPHS
# --------------------------------------------------

colors = [
    "#1DB954",
    "#3498DB",
    "#E67E22",
    "#9B59B6"
]

plot_metrics = [
    (
        "silhouette",
        "Silhouette Score",
        "comparison_silhouette.png"
    ),
    (
        "davies_bouldin",
        "Davies-Bouldin Index",
        "comparison_davies_bouldin.png"
    ),
    (
        "calinski_harabasz",
        "Calinski-Harabasz Score",
        "comparison_calinski_harabasz.png"
    ),
    (
        "normalized_entropy",
        "Normalized Cluster Entropy",
        "comparison_entropy.png"
    ),
    (
        "training_seconds",
        "Training Time (Seconds)",
        "comparison_runtime.png"
    )
]

for metric, title, filename in plot_metrics:

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        results_df["algorithm"],
        results_df[metric],
        color=colors
    )

    if metric == "training_seconds":
        plt.yscale("log")
        title += " — Log Scale"

    for bar in bars:

        height = bar.get_height()

        plt.annotate(
            f"{height:.4f}",
            (
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center"
        )

    plt.title(title)

    plt.ylabel(metric.replace("_", " ").title())

    plt.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(
        f"figures/{filename}",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# CLUSTER SIZE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(11, 6))

bottom = np.zeros(len(results_df))

for column, label, color in [
    (
        "largest_cluster",
        "Largest Cluster",
        "#3498DB"
    ),
    (
        "middle_cluster",
        "Middle Cluster",
        "#1DB954"
    ),
    (
        "smallest_cluster",
        "Smallest Cluster",
        "#E67E22"
    )
]:

    values = results_df[column].to_numpy()

    plt.bar(
        results_df["algorithm"],
        values,
        bottom=bottom,
        label=label,
        color=color
    )

    bottom += values

plt.title("Cluster Size Distribution Comparison")

plt.ylabel("Number of Tracks")

plt.legend()

plt.tight_layout()

plt.savefig(
    "figures/comparison_cluster_distribution.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# COMMON PCA PROJECTION
# --------------------------------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 11),
    sharex=True,
    sharey=True
)

cluster_colors = [
    "#3498DB",
    "#1DB954",
    "#E67E22"
]

for ax, algorithm in zip(
    axes.ravel(),
    algorithms
):

    labels = assignments[
        algorithm
    ].to_numpy()

    # Order clusters by size for visualization
    ordered_clusters = (
        pd.Series(labels)
        .value_counts()
        .index
        .tolist()
    )

    for rank, cluster_id in enumerate(
        ordered_clusters
    ):

        mask = labels == cluster_id

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=16,
            alpha=0.55,
            color=cluster_colors[rank],
            label=f"Cluster: {mask.sum()} tracks"
        )

    ax.set_title(algorithm)

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    ax.legend(fontsize=8)

fig.suptitle(
    "Clustering Comparison: Identical 1,000 Tracks",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "figures/comparison_common_pca.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)

print("FINAL ALGORITHM COMPARISON")

print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

print("\nCOMMON PCA EXPLAINED VARIANCE:")

print(
    f"{pca.explained_variance_ratio_.sum():.2%}"
)

print("\nFILES GENERATED:")

print("results/algorithm_comparison_1000.csv")

print("results/algorithm_ari_matrix.csv")

print("data/algorithm_assignments_1000.parquet")

print("figures/algorithm_ari_heatmap.png")

print("figures/comparison_silhouette.png")

print("figures/comparison_davies_bouldin.png")

print("figures/comparison_calinski_harabasz.png")

print("figures/comparison_entropy.png")

print("figures/comparison_runtime.png")

print("figures/comparison_cluster_distribution.png")

print("figures/comparison_common_pca.png")

elapsed_time = time.perf_counter() - start_time

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nALGORITHM COMPARISON COMPLETED")
