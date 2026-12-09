
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from scipy.cluster.hierarchy import linkage, dendrogram

start_time = time.perf_counter()

print("=" * 60)
print("AGGLOMERATIVE HIERARCHICAL CLUSTERING")
print("=" * 60)

sample_sizes = [1000, 5000, 10000]

results = []

for size in sample_sizes:

    print(f"\nPROCESSING {size:,} TRACKS")
    print("-" * 50)

    df = pd.read_parquet(
        f"data/spotify_scaled_{size}.parquet"
    )

    features = df.columns.drop("track_id").tolist()

    X = df[features].to_numpy()

    model = AgglomerativeClustering(
        n_clusters=3,
        metric="euclidean",
        linkage="ward"
    )

    model_start = time.perf_counter()

    labels = model.fit_predict(X)

    training_time = time.perf_counter() - model_start

    df["cluster"] = labels

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=min(3000, len(X)),
        random_state=42
    )

    db_score = davies_bouldin_score(X, labels)

    ch_score = calinski_harabasz_score(X, labels)

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {db_score:.4f}")
    print(f"Calinski-Harabasz Score: {ch_score:.4f}")
    print(f"Training time: {training_time:.4f} seconds")

    results.append({
        "algorithm": "AHC",
        "sample_size": size,
        "k": 3,
        "silhouette": silhouette,
        "davies_bouldin": db_score,
        "calinski_harabasz": ch_score,
        "training_seconds": training_time
    })

    cluster_sizes = (
        df["cluster"]
        .value_counts()
        .sort_index()
    )

    print("\nCLUSTER DISTRIBUTION:")

    for cluster, count in cluster_sizes.items():

        print(
            f"Cluster {cluster}: "
            f"{count:,} tracks "
            f"({count / size * 100:.2f}%)"
        )

    # Save cluster assignments
    df[["track_id", "cluster"]].to_parquet(
        f"data/spotify_ahc_{size}.parquet",
        index=False
    )

    # Generate detailed results for 10,000 tracks
    if size == 10000:

        original_df = pd.read_parquet(
            "data/spotify_sample_100k.parquet"
        )

        original_df = original_df.merge(
            df[["track_id", "cluster"]],
            on="track_id",
            validate="one_to_one"
        )

        original_features = [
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

        profiles = original_df.groupby("cluster")[
            original_features
        ].mean()

        print("\nAHC CLUSTER AUDIO PROFILES:")
        print(profiles.T.round(4).to_string())

        profiles.to_csv(
            "results/ahc_cluster_profiles.csv"
        )

        cluster_sizes.to_csv(
            "results/ahc_cluster_sizes.csv"
        )

        # PCA visualization
        pca = PCA(n_components=2)

        X_pca = pca.fit_transform(X)

        plt.figure(figsize=(10, 7))

        colors = [
            "#1DB954",
            "#3498DB",
            "#E67E22"
        ]

        for cluster in range(3):

            mask = labels == cluster

            plt.scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                s=10,
                alpha=0.35,
                color=colors[cluster],
                label=f"Cluster {cluster}"
            )

        plt.title("Spotify AHC Clustering: PCA")
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            "figures/ahc_pca_clusters.png",
            dpi=300
        )

        plt.close()

        # Standardized feature heatmap
        scaled_profiles = df.groupby("cluster")[
            features
        ].mean()

        plt.figure(figsize=(13, 5))

        sns.heatmap(
            scaled_profiles,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.5
        )

        plt.title("AHC Cluster Feature Profiles")
        plt.xlabel("Audio Features")
        plt.ylabel("Cluster")
        plt.tight_layout()

        plt.savefig(
            "figures/ahc_cluster_heatmap.png",
            dpi=300
        )

        plt.close()

# Generate dendrogram using 1,000 tracks
print("\nGENERATING DENDROGRAM...")

small_df = pd.read_parquet(
    "data/spotify_scaled_1000.parquet"
)

X_small = small_df.drop(
    columns=["track_id"]
).to_numpy()

Z = linkage(
    X_small,
    method="ward",
    metric="euclidean"
)

plt.figure(figsize=(14, 7))

dendrogram(
    Z,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90,
    leaf_font_size=9
)

plt.title(
    "Spotify Hierarchical Clustering Dendrogram"
)

plt.xlabel("Truncated Cluster Groups")
plt.ylabel("Ward Linkage Distance")
plt.tight_layout()

plt.savefig(
    "figures/ahc_dendrogram.png",
    dpi=300
)

plt.close()

# Save all experimental results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/ahc_metrics.csv",
    index=False
)

print("\nAHC PERFORMANCE SUMMARY:")
print(results_df.round(4).to_string(index=False))

elapsed_time = time.perf_counter() - start_time

print(f"\nTotal execution time: {elapsed_time:.2f} seconds")

print("\nAGGLOMERATIVE CLUSTERING COMPLETED")
