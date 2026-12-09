
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from pathlib import Path

start_time = time.perf_counter()

print("=" * 60)
print("K-MEANS: OPTIMAL CLUSTER SELECTION")
print("=" * 60)

# Load standardized sample
df = pd.read_parquet(
    "data/spotify_scaled_10000.parquet"
)

# Exclude track identifiers
X = df.drop(columns=["track_id"]).to_numpy()

print(f"\nDataset dimensions: {X.shape}")

# Candidate numbers of clusters
k_values = range(2, 16)

results = []

for k in k_values:

    model_start = time.perf_counter()

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
        max_iter=300
    )

    labels = model.fit_predict(X)

    runtime = time.perf_counter() - model_start

    inertia = model.inertia_

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=3000,
        random_state=42
    )

    db_score = davies_bouldin_score(X, labels)

    ch_score = calinski_harabasz_score(X, labels)

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette": silhouette,
        "davies_bouldin": db_score,
        "calinski_harabasz": ch_score,
        "runtime_seconds": runtime
    })

    print(
        f"K={k:2d} | "
        f"WCSS={inertia:10.2f} | "
        f"Silhouette={silhouette:.4f} | "
        f"DB={db_score:.4f} | "
        f"Time={runtime:.2f}s"
    )

# Convert results into a DataFrame
results_df = pd.DataFrame(results)

# Identify best candidate by silhouette score
best_row = results_df.loc[
    results_df["silhouette"].idxmax()
]

best_k = int(best_row["k"])

print("\nBEST K BASED ON SILHOUETTE SCORE:")
print(f"Number of clusters: {best_k}")
print(f"Silhouette score: {best_row['silhouette']:.4f}")

# Create output folders
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# Save numerical results
results_df.to_csv(
    "results/kmeans_optimal_k.csv",
    index=False
)

# Graph 1: Elbow method
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["k"],
    results_df["inertia"],
    marker="o",
    color="#1DB954",
    linewidth=2.5
)

plt.title("Spotify K-Means: Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "figures/kmeans_elbow_method.png",
    dpi=300
)

plt.close()

# Graph 2: Silhouette score
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["k"],
    results_df["silhouette"],
    marker="o",
    color="#1DB954",
    linewidth=2.5
)

plt.axvline(
    best_k,
    color="red",
    linestyle="--",
    label=f"Best silhouette K = {best_k}"
)

plt.title("Spotify K-Means: Silhouette Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "figures/kmeans_silhouette_analysis.png",
    dpi=300
)

plt.close()

# Graph 3: Davies-Bouldin index
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["k"],
    results_df["davies_bouldin"],
    marker="o",
    color="#1DB954",
    linewidth=2.5
)

plt.title("Spotify K-Means: Davies-Bouldin Index")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Davies-Bouldin Index")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "figures/kmeans_davies_bouldin.png",
    dpi=300
)

plt.close()

print("\nFILES GENERATED:")
print("results/kmeans_optimal_k.csv")
print("figures/kmeans_elbow_method.png")
print("figures/kmeans_silhouette_analysis.png")
print("figures/kmeans_davies_bouldin.png")

elapsed_time = time.perf_counter() - start_time

print(f"\nTotal execution time: {elapsed_time:.2f} seconds")

print("\nOPTIMAL CLUSTER ANALYSIS COMPLETED")
