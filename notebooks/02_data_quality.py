
import duckdb
import time

file_path = r"C:\Users\shahr\Downloads\spotify-huge-audio-features.parquet"

start_time = time.perf_counter()

# Create DuckDB connection
con = duckdb.connect()

# Control memory consumption
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")

print("=" * 60)
print("SPOTIFY DATA QUALITY ANALYSIS")
print("=" * 60)

# Count total records and unique tracks
result = con.execute("""
    SELECT
        COUNT(*) AS total_records,
        COUNT(DISTINCT track_id) AS unique_tracks
    FROM read_parquet(?)
""", [file_path]).fetchone()

total_records, unique_tracks = result

duplicates = total_records - unique_tracks

print(f"\nTotal records: {total_records:,}")
print(f"Unique tracks: {unique_tracks:,}")
print(f"Repeated track records: {duplicates:,}")
print(f"Repeated record percentage: {duplicates / total_records * 100:.2f}%")

# Selected clustering features
features = [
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

print("\nFEATURE QUALITY ANALYSIS:")

for feature in features:
    result = con.execute(f"""
        SELECT
            COUNT(*) - COUNT({feature}) AS missing,
            MIN({feature}) AS minimum,
            MAX({feature}) AS maximum,
            AVG({feature}) AS mean,
            STDDEV({feature}) AS std
        FROM read_parquet(?)
    """, [file_path]).fetchone()

    missing, minimum, maximum, mean, std = result

    print(f"\nFeature: {feature}")
    print(f"Missing values: {missing:,}")
    print(f"Minimum: {minimum:.4f}")
    print(f"Maximum: {maximum:.4f}")
    print(f"Mean: {mean:.4f}")
    print(f"Standard deviation: {std:.4f}")

con.close()

elapsed_time = time.perf_counter() - start_time

print(f"\nExecution time: {elapsed_time:.2f} seconds")
print("\nDATA QUALITY ANALYSIS COMPLETED")
