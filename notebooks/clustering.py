import os
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram
from pyclustering.cluster.cure import cure

FILE_NAME = "data/raw/spotify-huge-audio-features.parquet"
SAMPLE_SIZE = 100000
K = 3

RAW = ["duration_ms", "tempo", "danceability", "energy", "loudness",
       "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]

FEATURES = ["duration_log", "tempo", "danceability", "energy", "loudness",
            "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]


def load_sample(path, size):
    file = pq.ParquetFile(path)
    fraction = size * 2 / file.metadata.num_rows
    pieces = []
    for i in range(file.num_row_groups):
        chunk = file.read_row_group(i, columns=["track_id"] + RAW).to_pandas()
        pieces.append(chunk.sample(frac=fraction, random_state=42))
    df = pd.concat(pieces)
    df = df.dropna()
    df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]
    df = df.drop_duplicates("track_id")
    df = df.sample(n=size, random_state=42).reset_index(drop=True)
    df["duration_log"] = np.log1p(df["duration_ms"])
    return df


def standardize(df):
    X = df[FEATURES].to_numpy()
    return (X - X.mean(axis=0)) / X.std(axis=0)


def score(X, labels):
    sil = silhouette_score(X, labels, sample_size=min(3000, len(X)), random_state=42)
    db = davies_bouldin_score(X, labels)
    return sil, db


def choose_k(X):
    rows = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        sil, db = score(X, labels)
        rows.append((k, model.inertia_, sil))
        print("  k =", k, "| inertia:", round(model.inertia_), "| silhouette:", round(sil, 3))
    return rows


def run_kmeans(X, k):
    start = time.time()
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    return labels, time.time() - start


def run_ahc(X, k):
    start = time.time()
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    return labels, time.time() - start


def run_cure(X, k):
    start = time.time()
    model = cure(X.tolist(), k, number_represent_points=5, compression=0.8, ccore=False)
    model.process()
    labels = np.zeros(len(X), dtype=int)
    for cluster_id, members in enumerate(model.get_clusters()):
        labels[members] = cluster_id
    return labels, time.time() - start


def describe_clusters(df, labels):
    table = df[RAW].copy()
    table["duration_min"] = table.pop("duration_ms") / 60000
    table["cluster"] = labels
    summary = table.groupby("cluster").mean().round(2)
    summary.insert(0, "songs", table["cluster"].value_counts().sort_index())
    return summary


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here)
    figures = os.path.join(project, "figures")
    os.makedirs(figures, exist_ok=True)

    print("##### Loading a sample of", SAMPLE_SIZE, "songs #####")
    df = load_sample(os.path.join(project, FILE_NAME), SAMPLE_SIZE)
    X = standardize(df)
    print("Songs:", len(df), "| Features:", len(FEATURES))

    print("\n##### Choosing k (10,000 songs) #####")
    rows = choose_k(X[:10000])
    ks = [r[0] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ks, [r[1] for r in rows], marker="o")
    ax1.set_title("Elbow method")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")
    ax2.plot(ks, [r[2] for r in rows], marker="o")
    ax2.set_title("Silhouette score")
    ax2.set_xlabel("k")
    plt.tight_layout()
    plt.savefig(os.path.join(figures, "ch7_choose_k.png"), dpi=150)
    plt.close()
    print("We use k =", K)

    print("\n##### K-means on all", len(X), "songs #####")
    labels, seconds = run_kmeans(X, K)
    sil, db = score(X, labels)
    print("Silhouette:", round(sil, 3), "| Davies-Bouldin:", round(db, 3), "| Time:", round(seconds, 1), "s")
    print("\nWhat each cluster looks like (averages):")
    print(describe_clusters(df, labels).to_string())

    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(X[:10000])
    plt.figure(figsize=(7, 5))
    plt.scatter(points[:, 0], points[:, 1], c=labels[:10000], s=3, cmap="viridis")
    plt.title("K-means clusters (10,000 songs, PCA view)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    plt.savefig(os.path.join(figures, "ch7_kmeans_pca.png"), dpi=150)
    plt.close()

    print("\n##### Hierarchical clustering (Ward) on 10,000 songs #####")
    ahc_labels, seconds = run_ahc(X[:10000], K)
    sil, db = score(X[:10000], ahc_labels)
    print("Silhouette:", round(sil, 3), "| Davies-Bouldin:", round(db, 3), "| Time:", round(seconds, 1), "s")

    plt.figure(figsize=(9, 4))
    dendrogram(linkage(X[:1000], method="ward"), truncate_mode="lastp", p=30, no_labels=True)
    plt.title("Dendrogram (1,000 songs, Ward linkage)")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(os.path.join(figures, "ch7_dendrogram.png"), dpi=150)
    plt.close()

    print("\n##### Comparing the three methods on the same 1,000 songs #####")
    small = X[:1000]
    results = {}
    for name, method in [("K-means", run_kmeans), ("Hierarchical", run_ahc), ("CURE", run_cure)]:
        method_labels, seconds = method(small, K)
        sil, db = score(small, method_labels)
        results[name] = method_labels
        print(" ", name.ljust(12), "| silhouette:", round(sil, 3),
              "| Davies-Bouldin:", round(db, 3), "| time:", round(seconds, 2), "s",
              "| cluster sizes:", sorted(np.bincount(method_labels).tolist(), reverse=True))

    print("\nHow much the methods agree (adjusted Rand index, 1 = same clusters):")
    names = list(results)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ari = adjusted_rand_score(results[names[i]], results[names[j]])
            print(" ", names[i], "vs", names[j], ":", round(ari, 3))