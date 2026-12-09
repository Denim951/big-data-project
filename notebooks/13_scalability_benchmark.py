
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import psutil
import threading
import time
import gc
import joblib

from pathlib import Path

from sklearn.cluster import (
    KMeans,
    MiniBatchKMeans
)

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

from threadpoolctl import threadpool_limits

start_time = time.perf_counter()

print("=" * 60)
print("SPOTIFY LARGE-SCALE CLUSTERING BENCHMARK")
print("=" * 60)

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

process = psutil.Process()

# Experiment configuration
sample_sizes = [
    100000,
    250000,
    500000,
    1000000
]

algorithms = [
    "K-Means",
    "MiniBatch K-Means"
]

results = []
agreement_results = []

# --------------------------------------------------
# MEMORY MONITOR
# --------------------------------------------------

class MemoryMonitor:

    def __init__(self):

        self.stop_event = threading.Event()

        self.baseline = process.memory_info().rss

        self.peak = self.baseline

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

    def monitor(self):

        while not self.stop_event.is_set():

            current = process.memory_info().rss

            self.peak = max(
                self.peak,
                current
            )

            self.stop_event.wait(0.01)

    def start(self):

        self.thread.start()

    def stop(self):

        self.stop_event.set()

        self.thread.join()

        self.peak = max(
            self.peak,
            process.memory_info().rss
        )

        return {
            "baseline_mb":
                self.baseline / 1024**2,

            "peak_rss_mb":
                self.peak / 1024**2,

            "additional_memory_mb":
                max(
                    0,
                    self.peak - self.baseline
                ) / 1024**2
        }


# --------------------------------------------------
# BENCHMARK EXPERIMENTS
# --------------------------------------------------

for size in sample_sizes:

    print("\n" + "=" * 60)

    print(f"PROCESSING {size:,} TRACKS")

    print("=" * 60)

    if size == 1000000:

        path = "data/spotify_scaled_1m.parquet"

    else:

        path = (
            f"data/spotify_large_scaled_"
            f"{size}.parquet"
        )

    df = pd.read_parquet(path)

    features = df.columns.drop(
        "track_id"
    ).tolist()

    X = np.ascontiguousarray(
        df[features].to_numpy(),
        dtype=np.float32
    )

    assert len(X) == size

    assert np.isfinite(X).all()

    print(f"Feature matrix: {X.shape}")

    print(
        f"Matrix memory: "
        f"{X.nbytes / 1024**2:.2f} MB"
    )

    # Identical evaluation observations
    # for both algorithms at this size
    rng = np.random.default_rng(42)

    evaluation_indices = rng.choice(
        len(X),
        size=min(3000, len(X)),
        replace=False
    )

    X_eval = X[evaluation_indices]

    labels_by_algorithm = {}

    for algorithm in algorithms:

        print("\n" + "-" * 50)

        print(f"ALGORITHM: {algorithm}")

        gc.collect()

        if algorithm == "K-Means":

            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10,
                max_iter=300,
                algorithm="lloyd"
            )

        else:

            model = MiniBatchKMeans(
                n_clusters=3,
                random_state=42,
                n_init=10,
                batch_size=4096,
                max_iter=300,
                max_no_improvement=10
            )

        print("Training model...", flush=True)

        monitor = MemoryMonitor()

        monitor.start()

        # Consistent thread limit
        try:

            with threadpool_limits(limits=4):

                model_start = time.perf_counter()

                model.fit(X)

                training_time = (
                    time.perf_counter()
                    - model_start
                )

        finally:

            memory_results = monitor.stop()

        # Predict cluster assignments
        prediction_start = time.perf_counter()

        with threadpool_limits(limits=4):

            labels = model.predict(X)

        prediction_time = (
            time.perf_counter()
            - prediction_start
        )

        labels_by_algorithm[algorithm] = labels

        assert len(np.unique(labels)) == 3

        # ------------------------------------------
        # EVALUATION
        # ------------------------------------------

        eval_labels = labels[evaluation_indices]

        silhouette = silhouette_score(
            X_eval,
            eval_labels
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

        probabilities = sizes / len(X)

        entropy = -np.sum(
            probabilities * np.log(probabilities)
        ) / np.log(3)

        sorted_sizes = sorted(
            sizes,
            reverse=True
        )

        print(f"Silhouette: {silhouette:.4f}")

        print(f"Davies-Bouldin: {db_score:.4f}")

        print(f"Calinski-Harabasz: {ch_score:.4f}")

        print(f"Normalized entropy: {entropy:.4f}")

        print(f"Cluster sizes: {sorted_sizes}")

        print(f"WCSS: {model.inertia_:.4f}")

        print(
            f"Training time: "
            f"{training_time:.4f} seconds"
        )

        print(
            f"Prediction time: "
            f"{prediction_time:.4f} seconds"
        )

        print(
            f"Peak process memory: "
            f"{memory_results['peak_rss_mb']:.2f} MB"
        )

        print(
            f"Additional training memory: "
            f"{memory_results['additional_memory_mb']:.2f} MB"
        )

        print(
            f"Training throughput: "
            f"{size / training_time:,.0f} tracks/sec"
        )

        results.append({
            "algorithm": algorithm,
            "sample_size": size,
            "k": 3,
            "silhouette": silhouette,
            "davies_bouldin": db_score,
            "calinski_harabasz": ch_score,
            "normalized_entropy": entropy,
            "wcss": float(model.inertia_),
            "wcss_per_track":
                float(model.inertia_) / size,
            "largest_cluster": sorted_sizes[0],
            "middle_cluster": sorted_sizes[1],
            "smallest_cluster": sorted_sizes[2],
            "largest_share": sizes.max() / size,
            "training_seconds": training_time,
            "prediction_seconds": prediction_time,
            "tracks_per_second":
                size / training_time,
            "iterations": model.n_iter_,
            "matrix_memory_mb":
                X.nbytes / 1024**2,
            **memory_results
        })

        # Save results after every experiment
        pd.DataFrame(results).to_csv(
            "results/scalability_benchmark.csv",
            index=False
        )

        # Save largest trained models
        if size == 1000000:

            tag = (
                "kmeans"
                if algorithm == "K-Means"
                else "minibatch_kmeans"
            )

            joblib.dump(
                model,
                f"models/{tag}_1m.pkl"
            )

        del model

        gc.collect()

    # ----------------------------------------------
    # ALGORITHM AGREEMENT
    # ----------------------------------------------

    ari = adjusted_rand_score(
        labels_by_algorithm["K-Means"],
        labels_by_algorithm["MiniBatch K-Means"]
    )

    print("\nALGORITHM AGREEMENT:")

    print(f"Adjusted Rand Index: {ari:.4f}")

    agreement_results.append({
        "sample_size": size,
        "adjusted_rand_index": ari
    })

    pd.DataFrame(agreement_results).to_csv(
        "results/scalability_ari.csv",
        index=False
    )

    # Save assignments for both algorithms
    assignments = df[["track_id"]].copy()

    assignments["kmeans_cluster"] = (
        labels_by_algorithm["K-Means"]
    )

    assignments["minibatch_cluster"] = (
        labels_by_algorithm["MiniBatch K-Means"]
    )

    assignments.to_parquet(
        f"data/scalability_assignments_{size}.parquet",
        index=False
    )

    del df
    del X
    del X_eval
    del assignments
    del labels_by_algorithm
    del labels

    gc.collect()


# --------------------------------------------------
# FINAL PERFORMANCE SUMMARY
# --------------------------------------------------

results_df = pd.DataFrame(results)

agreement_df = pd.DataFrame(
    agreement_results
)

print("\n" + "=" * 60)

print("SCALABILITY BENCHMARK SUMMARY")

print("=" * 60)

summary_columns = [
    "algorithm",
    "sample_size",
    "silhouette",
    "davies_bouldin",
    "normalized_entropy",
    "training_seconds",
    "peak_rss_mb",
    "additional_memory_mb"
]

print(
    results_df[summary_columns]
    .round(4)
    .to_string(index=False)
)

# Calculate MiniBatch speedup
runtime_pivot = results_df.pivot(
    index="sample_size",
    columns="algorithm",
    values="training_seconds"
)

speedup = pd.DataFrame({
    "sample_size": runtime_pivot.index,

    "kmeans_seconds":
        runtime_pivot["K-Means"].values,

    "minibatch_seconds":
        runtime_pivot["MiniBatch K-Means"].values,

    "speedup":
        (
            runtime_pivot["K-Means"]
            / runtime_pivot["MiniBatch K-Means"]
        ).values
})

print("\nMINIBATCH SPEEDUP:")

print(
    speedup.round(4).to_string(index=False)
)

speedup.to_csv(
    "results/scalability_speedup.csv",
    index=False
)

print("\nADJUSTED RAND INDEX:")

print(
    agreement_df.round(4).to_string(index=False)
)

# --------------------------------------------------
# SCALABILITY VISUALIZATIONS
# --------------------------------------------------

plot_metrics = [
    (
        "training_seconds",
        "Training Time (Seconds)",
        "scalability_runtime.png"
    ),
    (
        "silhouette",
        "Silhouette Score",
        "scalability_silhouette.png"
    ),
    (
        "davies_bouldin",
        "Davies-Bouldin Index",
        "scalability_davies_bouldin.png"
    ),
    (
        "wcss_per_track",
        "WCSS Per Track",
        "scalability_wcss.png"
    ),
    (
        "peak_rss_mb",
        "Peak Process Memory (MB)",
        "scalability_memory.png"
    ),
    (
        "additional_memory_mb",
        "Additional Training Memory (MB)",
        "scalability_additional_memory.png"
    ),
    (
        "tracks_per_second",
        "Training Throughput (Tracks/Second)",
        "scalability_throughput.png"
    )
]

colors = {
    "K-Means": "#1DB954",
    "MiniBatch K-Means": "#3498DB"
}

for metric, title, filename in plot_metrics:

    plt.figure(figsize=(10, 6))

    for algorithm in algorithms:

        subset = results_df[
            results_df["algorithm"] == algorithm
        ].sort_values("sample_size")

        plt.plot(
            subset["sample_size"],
            subset[metric],
            marker="o",
            linewidth=2,
            markersize=7,
            label=algorithm,
            color=colors[algorithm]
        )

    plt.xticks(
        sample_sizes,
        ["100K", "250K", "500K", "1M"]
    )

    plt.title(
        f"Spotify Clustering: {title}"
    )

    plt.xlabel("Number of Unique Tracks")

    plt.ylabel(title)

    plt.legend()

    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        f"figures/{filename}",
        dpi=300
    )

    plt.close()

# Speedup graph
plt.figure(figsize=(10, 6))

bars = plt.bar(
    ["100K", "250K", "500K", "1M"],
    speedup["speedup"],
    color="#1DB954"
)

plt.axhline(
    1,
    color="black",
    linestyle="--"
)

for bar in bars:

    height = bar.get_height()

    plt.annotate(
        f"{height:.2f}x",
        (
            bar.get_x() + bar.get_width() / 2,
            height
        ),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center"
    )

plt.title("MiniBatch K-Means Training Speedup")

plt.xlabel("Number of Unique Tracks")

plt.ylabel("K-Means Time / MiniBatch Time")

plt.margins(y=0.15)

plt.tight_layout()

plt.savefig(
    "figures/scalability_speedup.png",
    dpi=300
)

plt.close()

# Agreement graph
plt.figure(figsize=(10, 6))

plt.plot(
    agreement_df["sample_size"],
    agreement_df["adjusted_rand_index"],
    marker="o",
    linewidth=2,
    color="#9B59B6"
)

plt.xticks(
    sample_sizes,
    ["100K", "250K", "500K", "1M"]
)

plt.ylim(-0.1, 1.05)

plt.title("K-Means vs. MiniBatch K-Means Agreement")

plt.xlabel("Number of Unique Tracks")

plt.ylabel("Adjusted Rand Index")

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "figures/scalability_ari.png",
    dpi=300
)

plt.close()

elapsed_time = time.perf_counter() - start_time

print("\nFILES GENERATED:")

print("results/scalability_benchmark.csv")

print("results/scalability_speedup.csv")

print("results/scalability_ari.csv")

print("models/kmeans_1m.pkl")

print("models/minibatch_kmeans_1m.pkl")

print("Four cluster assignment files")

print("Nine scalability visualization files")

print(
    f"\nTotal execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nSCALABILITY BENCHMARK COMPLETED")
