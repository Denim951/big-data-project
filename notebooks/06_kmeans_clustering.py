
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY FINAL K-MEANS CLUSTERING")
print("=" * 60)

# Load standardized dataset
df = pd.read_parquet(
    "data/spotify_scaled_100k.parquet"
)

features = df.columns.drop("track_id").tolist()

X = df[features].to_numpy()

print(f"\nDataset dimensions: {X.shape}")

# Train K-means model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10,
    max_iter=300
)

model_start = time.perf_counter()

labels = model.fit_predict(X)

training_time = time.perf_counter() - model_start

df["cluster"] = labels

# Evaluate clustering
silhouette = silhouette_score(
    X,
    labels,
    sample_size=3000,
    random_state=42
)

db_score = davies_bouldin_score(X, labels)

ch_score = calinski_harabasz_score(X, labels)

print("\nMODEL PERFORMANCE:")
print(f"Number of clusters: {model.n_clusters}")
print(f"Silhouette Score: {silhouette:.4f}")
print(f"Davies-Bouldin Index: {db_score:.4f}")
print(f"Calinski-Harabasz Score: {ch_score:.4f}")
print(f"WCSS: {model.inertia_:.4f}")
print(f"Training time: {training_time:.4f} seconds")
print(f"Iterations: {model.n_iter_}")

# Calculate cluster sizes
cluster_sizes = df["cluster"].value_counts().sort_index()

print("\nCLUSTER DISTRIBUTION:")

for cluster, count in cluster_sizes.items():

    percentage = count / len(df) * 100

    print(
        f"Cluster {cluster}: "
        f"{count:,} tracks ({percentage:.2f}%)"
    )

# Load original unscaled features
original_df = pd.read_parquet(
    "data/spotify_sample_100k.parquet"
)

# Match cluster assignments using track ID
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

# Original-scale cluster profiles
profiles = original_df.groupby("cluster")[
    original_features
].mean()

print("\nCLUSTER AUDIO PROFILES:")
print(profiles.T.round(4).to_string())

# Standardized cluster profiles
scaled_profiles = df.groupby("cluster")[
    features
].mean()

# Save numerical results
profiles.to_csv(
    "results/kmeans_cluster_profiles.csv"
)

scaled_profiles.to_csv(
    "results/kmeans_scaled_profiles.csv"
)

cluster_sizes.to_csv(
    "results/kmeans_cluster_sizes.csv"
)

metrics = pd.DataFrame([{
    "algorithm": "K-Means",
    "sample_size": len(df),
    "k": 3,
    "silhouette": silhouette,
    "davies_bouldin": db_score,
    "calinski_harabasz": ch_score,
    "inertia": model.inertia_,
    "training_seconds": training_time
}])

metrics.to_csv(
    "results/kmeans_100k_metrics.csv",
    index=False
)

# Save cluster assignments
original_df.to_parquet(
    "data/spotify_kmeans_clustered.parquet",
    index=False
)

# Save trained model
joblib.dump(
    model,
    "models/kmeans_model.pkl"
)

# Visualization 1: Cluster distribution
plt.figure(figsize=(9, 6))

bars = plt.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values,
    color=["#1DB954", "#3498DB", "#E67E22"]
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.title("Spotify K-Means Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Tracks")
plt.tight_layout()

plt.savefig(
    "figures/kmeans_cluster_distribution.png",
    dpi=300
)

plt.close()

# Visualization 2: PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

print("\nPCA EXPLAINED VARIANCE:")

print(
    f"PC1: "
    f"{pca.explained_variance_ratio_[0] * 100:.2f}%"
)

print(
    f"PC2: "
    f"{pca.explained_variance_ratio_[1] * 100:.2f}%"
)

print(
    f"Total: "
    f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
)

# Sample points for clearer visualization
rng = np.random.default_rng(42)

plot_indices = rng.choice(
    len(X),
    size=10000,
    replace=False
)

plt.figure(figsize=(10, 7))

colors = ["#1DB954", "#3498DB", "#E67E22"]

for cluster in range(3):

    idx = plot_indices[
        labels[plot_indices] == cluster
    ]

    plt.scatter(
        X_pca[idx, 0],
        X_pca[idx, 1],
        s=10,
        alpha=0.35,
        color=colors[cluster],
        label=f"Cluster {cluster}"
    )

# Transform centroids into PCA space
centroids_pca = pca.transform(
    model.cluster_centers_
)

plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    marker="X",
    s=250,
    color="black",
    label="Centroids"
)

plt.title("Spotify K-Means Clustering: PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()

plt.savefig(
    "figures/kmeans_pca_clusters.png",
    dpi=300
)

plt.close()

# Visualization 3: Feature profile heatmap
plt.figure(figsize=(13, 5))

sns.heatmap(
    scaled_profiles,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5
)

plt.title("Spotify K-Means Cluster Feature Profiles")
plt.xlabel("Audio Features")
plt.ylabel("Cluster")
plt.tight_layout()

plt.savefig(
    "figures/kmeans_cluster_heatmap.png",
    dpi=300
)

plt.close()

elapsed_time = time.perf_counter() - start_time

print("\nFILES GENERATED:")
print("results/kmeans_cluster_profiles.csv")
print("results/kmeans_scaled_profiles.csv")
print("results/kmeans_cluster_sizes.csv")
print("results/kmeans_100k_metrics.csv")
print("models/kmeans_model.pkl")
print("data/spotify_kmeans_clustered.parquet")
print("figures/kmeans_cluster_distribution.png")
print("figures/kmeans_pca_clusters.png")
print("figures/kmeans_cluster_heatmap.png")

print(f"\nTotal execution time: {elapsed_time:.2f} seconds")

print("\nK-MEANS CLUSTERING COMPLETED")
