
import time

from pyclustering.cluster.cure import cure

print("=" * 60)
print("CURE FUNCTIONALITY TEST")
print("=" * 60)

# Simple dataset with two obvious clusters
data = [
    [1, 1],
    [1, 2],
    [2, 1],
    [8, 8],
    [8, 9],
    [9, 8]
]

start_time = time.perf_counter()

model = cure(
    data,
    number_cluster=2,
    number_represent_points=3,
    compression=0.5,
    ccore=False
)

model.process()

clusters = model.get_clusters()
representatives = model.get_representors()
means = model.get_means()

print("\nClusters:")
print(clusters)

print("\nRepresentative points:")
print(representatives)

print("\nCluster means:")
print(means)

# Verify correct clustering
actual = {frozenset(c) for c in clusters}

expected = {
    frozenset([0, 1, 2]),
    frozenset([3, 4, 5])
}

assert actual == expected, "Unexpected clusters"

elapsed_time = time.perf_counter() - start_time

print(f"\nExecution time: {elapsed_time:.4f} seconds")

print("\nCURE FUNCTIONALITY TEST PASSED")
