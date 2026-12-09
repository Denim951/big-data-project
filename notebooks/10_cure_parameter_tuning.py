
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from pyclustering.cluster.cure import cure
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

start_time = time.perf_counter()

print("=" * 60)
print("CURE PARAMETER SENSITIVITY ANALYSIS")
print("=" * 60)

# Load identical 1,000-track dataset
df = pd.read_parquet(
    "data/spotify_scaled_1000.parquet"
)

X = df.drop(columns=["track_id"]).to_numpy()

data = X.tolist()

print(f"\nDataset dimensions: {X.shape}")

representative_values = [3, 5, 10]

compression_values = [0.2, 0.5, 0.8]

results = []

experiment = 0

for representatives in representative_values:

    for compression in compression_values:

        experiment += 1

        print("\n" + "-" * 60)

        print(f"EXPERIMENT {experiment}/9")

        print(f"Representative points: {representatives}")

        print(f"Compression: {compression}")

        print("Training...", flush=True)

        model = cure(
            data,
            number_cluster=3,
            number_represent_points=representatives,
            compression=compression,
            ccore=False
        )

        model_start = time.perf_counter()

        model.process()

        runtime = time.perf_counter() - model_start

        clusters = model.get_clusters()

        labels = np.full(len(X), -1, dtype=int)

        for cluster_id, members in enumerate(clusters):

            labels[members] = cluster_id

        # Verify assignments
        all_members = [
            member
            for cluster in clusters
            for member in cluster
        ]

        assert len(clusters) == 3

        assert sorted(all_members) == list(range(len(X)))

        assert np.all(labels >= 0)

        # Evaluation metrics
        silhouette = silhouette_score(X, labels)

        db_score = davies_bouldin_score(X, labels)

        ch_score = calinski_harabasz_score(X, labels)

        # Cluster size analysis
        sizes = np.bincount(labels, minlength=3)

        sorted_sizes = sorted(sizes, reverse=True)

        largest_share = sizes.max() / len(X)

        smallest_share = sizes.min() / len(X)

        # Normalized cluster entropy
        probabilities = sizes / len(X)

        probabilities = probabilities[
            probabilities > 0
        ]

        entropy = -np.sum(
            probabilities * np.log(probabilities)
        ) / np.log(3)

        # Save assignments for later comparison
        assignments = df[["track_id"]].copy()

        assignments["cluster"] = labels

        compression_tag = str(compression).replace(".", "_")

        assignments.to_parquet(
            f"data/cure_r{representatives}"
            f"_c{compression_tag}_1000.parquet",
            index=False
        )

        results.append({
            "representatives": representatives,
            "compression": compression,
            "silhouette": silhouette,
            "davies_bouldin": db_score,
            "calinski_harabasz": ch_score,
            "largest_cluster": sorted_sizes[0],
            "middle_cluster": sorted_sizes[1],
            "smallest_cluster": sorted_sizes[2],
            "largest_share": largest_share,
            "smallest_share": smallest_share,
            "normalized_entropy": entropy,
            "training_seconds": runtime
        })

        print(f"Silhouette: {silhouette:.4f}")

        print(f"Davies-Bouldin: {db_score:.4f}")

        print(f"Calinski-Harabasz: {ch_score:.4f}")

        print(f"Cluster sizes: {sorted_sizes}")

        print(f"Largest cluster: {largest_share:.2%}")

        print(f"Smallest cluster: {smallest_share:.2%}")

        print(f"Normalized entropy: {entropy:.4f}")

        print(f"Training time: {runtime:.4f} seconds")

        # Save intermediate results
        pd.DataFrame(results).to_csv(
            "results/cure_parameter_tuning.csv",
            index=False
        )

# Final results
results_df = pd.DataFrame(results)

print("\n" + "=" * 60)

print("CURE PARAMETER TUNING SUMMARY")

print("=" * 60)

print(results_df.round(4).to_string(index=False))

# Exploratory balance criteria
# These are heuristics, not universal requirements.
candidates = results_df[
    (results_df["largest_share"] <= 0.90)
    & (results_df["smallest_share"] >= 0.01)
]

print("\nCONFIGURATION SELECTION:")

if len(candidates) > 0:

    best = candidates.sort_values(
        "silhouette",
        ascending=False
    ).iloc[0]

    print("Configuration meeting balance criteria:")

    print(best.to_string())

else:

    print(
        "No configuration satisfied the "
        "exploratory cluster balance criteria."
    )

    print("\nLeast imbalanced configuration:")

    best = results_df.sort_values(
        "normalized_entropy",
        ascending=False
    ).iloc[0]

    print(best.to_string())

    print(
        "\nThis configuration is not necessarily "
        "a satisfactory clustering solution."
    )

# Generate parameter sensitivity heatmaps
plot_metrics = [
    (
        "silhouette",
        "Silhouette Score",
        "cure_tuning_silhouette.png",
        "Greens"
    ),
    (
        "largest_share",
        "Largest Cluster Share",
        "cure_tuning_imbalance.png",
        "Reds"
    ),
    (
        "normalized_entropy",
        "Normalized Cluster Entropy",
        "cure_tuning_entropy.png",
        "Blues"
    ),
    (
        "training_seconds",
        "Training Time (Seconds)",
        "cure_tuning_runtime.png",
        "Oranges"
    )
]

for metric, title, filename, cmap in plot_metrics:

    pivot = results_df.pivot(
        index="representatives",
        columns="compression",
        values=metric
    )

    plt.figure(figsize=(8, 5))

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap=cmap,
        linewidths=0.5
    )

    plt.title(f"CURE Parameter Tuning: {title}")

    plt.xlabel("Compression Factor")

    plt.ylabel("Representative Points")

    plt.tight_layout()

    plt.savefig(
        f"figures/{filename}",
        dpi=300
    )

    plt.close()

elapsed_time = time.perf_counter() - start_time

print("\nFILES GENERATED:")

print("results/cure_parameter_tuning.csv")

print("figures/cure_tuning_silhouette.png")

print("figures/cure_tuning_imbalance.png")

print("figures/cure_tuning_entropy.png")

print("figures/cure_tuning_runtime.png")

print("\nNine cluster assignment files saved.")

print(f"\nTotal execution time: {elapsed_time:.2f} seconds")

print("\nCURE PARAMETER TUNING COMPLETED")
