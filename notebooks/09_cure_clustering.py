
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from pyclustering.cluster.cure import cure
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY CURE CLUSTERING")
print("=" * 60)

# Initial sample size
size = 1000

# Load standardized Spotify data
df = pd.read_parquet(
    f"data/spotify_scaled_{size}.parquet"
)

features = df.columns.drop("track_id").tolist()

X = df[features].to_numpy()

print(f"\nDataset dimensions: {X.shape}")

# Convert NumPy data to Python lists
data = X.tolist()

print("\nCURE CONFIGURATION:")
print("Number of clusters: 3")
print("Representative points: 5")
print("Compression factor: 0.5")
print("Implementation: Python")

# Initialize CURE
model = cure(
    data,
    number_cluster=3,
    number_represent_points=5,
    compression=0.5,
    ccore=False
)

print("\nTraining CURE model...", flush=True)

model_start = time.perf_counter()

model.process()

training_time = time.perf_counter() - model_start

# Extract cluster information
clusters = model.get_clusters()

representatives = model.get_representors()

means = model.get_means()

# Convert cluster memberships into labels
labels = np.full(len(X), -1, dtype=int)

for cluster_id, members in enumerate(clusters):

    labels[members] = cluster_id

# Verify cluster assignments
all_members = [
    member
    for cluster in clusters
    for member in cluster
]

assert len(clusters) == 3

assert sorted(all_members) == list(range(len(X)))

assert np.all(labels >= 0)

df["cluster"] = labels

print("\nAll tracks successfully assigned.")

# Evaluate clustering performance
silhouette = silhouette_score(
    X,
    labels,
    sample_size=min(3000, len(X)),
    random_state=42
)

db_score = davies_bouldin_score(
    X,
    labels
)

ch_score = calinski_harabasz_score(
    X,
    labels
)

print("\nMODEL PERFORMANCE:")

print(f"Number of clusters: {len(clusters)}")

print(f"Silhouette Score: {silhouette:.4f}")

print(f"Davies-Bouldin Index: {db_score:.4f}")

print(f"Calinski-Harabasz Score: {ch_score:.4f}")

print(f"Training time: {training_time:.4f} seconds")

# Cluster distribution
cluster_sizes = (
    df["cluster"]
    .value_counts()
    .sort_index()
)

print("\nCLUSTER DISTRIBUTION:")

for cluster_id, count in cluster_sizes.items():

    percentage = count / len(df) * 100

    print(
        f"Cluster {cluster_id}: "
        f"{count:,} tracks "
        f"({percentage:.2f}%)"
    )

# Load original audio features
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

# Calculate cluster profiles
profiles = original_df.groupby("cluster")[
    original_features
].mean()

scaled_profiles = df.groupby("cluster")[
    features
].mean()

print("\nCURE CLUSTER AUDIO PROFILES:")

print(profiles.T.round(4).to_string())

# Save performance metrics
metrics = pd.DataFrame([{
    "algorithm": "CURE",
    "sample_size": size,
    "k": 3,
    "representative_points": 5,
    "compression": 0.5,
    "silhouette": silhouette,
    "davies_bouldin": db_score,
    "calinski_harabasz": ch_score,
    "training_seconds": training_time
}])

metrics.to_csv(
    f"results/cure_{size}_metrics.csv",
    index=False
)

profiles.to_csv(
    f"results/cure_{size}_cluster_profiles.csv"
)

scaled_profiles.to_csv(
    f"results/cure_{size}_scaled_profiles.csv"
)

cluster_sizes.to_csv(
    f"results/cure_{size}_cluster_sizes.csv"
)

# Save cluster assignments
df[["track_id", "cluster"]].to_parquet(
    f"data/spotify_cure_{size}.parquet",
    index=False
)

# Save representative points
representative_records = []

for cluster_id, points in enumerate(representatives):

    for point_id, point in enumerate(points):

        record = {
            "cluster": cluster_id,
            "representative_id": point_id
        }

        record.update(
            dict(zip(features, point))
        )

        representative_records.append(record)

pd.DataFrame(representative_records).to_csv(
    f"results/cure_{size}_representatives.csv",
    index=False
)

# PCA visualization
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

colors = [
    "#1DB954",
    "#3498DB",
    "#E67E22"
]

plt.figure(figsize=(11, 8))

for cluster_id in range(3):

    mask = labels == cluster_id

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        s=20,
        alpha=0.45,
        color=colors[cluster_id],
        label=f"Cluster {cluster_id}"
    )

    # Transform representative points
    rep_array = np.asarray(
        representatives[cluster_id]
    )

    rep_pca = pca.transform(rep_array)

    plt.scatter(
        rep_pca[:, 0],
        rep_pca[:, 1],
        marker="D",
        s=100,
        color=colors[cluster_id],
        edgecolors="black",
        linewidths=1.5,
        label=f"C{cluster_id} representatives"
    )

# Plot cluster means
means_pca = pca.transform(
    np.asarray(means)
)

plt.scatter(
    means_pca[:, 0],
    means_pca[:, 1],
    marker="X",
    s=250,
    color="black",
    label="Cluster means"
)

plt.title(
    f"Spotify CURE Clustering: {size:,} Tracks"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"figures/cure_{size}_pca_clusters.png",
    dpi=300
)

plt.close()

# Cluster feature heatmap
plt.figure(figsize=(13, 5))

sns.heatmap(
    scaled_profiles,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5
)

plt.title("CURE Cluster Audio Feature Profiles")
plt.xlabel("Audio Features")
plt.ylabel("Cluster")
plt.tight_layout()

plt.savefig(
    f"figures/cure_{size}_cluster_heatmap.png",
    dpi=300
)

plt.close()

# Cluster distribution graph
plt.figure(figsize=(9, 6))

bars = plt.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values,
    color=colors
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

plt.title("Spotify CURE Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Tracks")
plt.tight_layout()

plt.savefig(
    f"figures/cure_{size}_cluster_distribution.png",
    dpi=300
)

plt.close()

print("\nFILES GENERATED:")

print(f"results/cure_{size}_metrics.csv")
print(f"results/cure_{size}_cluster_profiles.csv")
print(f"results/cure_{size}_scaled_profiles.csv")
print(f"results/cure_{size}_cluster_sizes.csv")
print(f"results/cure_{size}_representatives.csv")
print(f"data/spotify_cure_{size}.parquet")
print(f"figures/cure_{size}_pca_clusters.png")
print(f"figures/cure_{size}_cluster_heatmap.png")
print(f"figures/cure_{size}_cluster_distribution.png")

elapsed_time = time.perf_counter() - start_time

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nCURE CLUSTERING COMPLETED")
