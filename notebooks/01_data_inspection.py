
import pyarrow.parquet as pq
import os

# Spotify dataset location
file_path = r"C:\Users\shahr\Downloads\spotify-huge-audio-features.parquet"

# Open Parquet file without loading the entire dataset
parquet_file = pq.ParquetFile(file_path)

# Dataset information
print("=" * 60)
print("SPOTIFY DATASET INSPECTION")
print("=" * 60)

print(f"File size: {os.path.getsize(file_path) / 1e9:.2f} GB")
print(f"Total rows: {parquet_file.metadata.num_rows:,}")
print(f"Total columns: {len(parquet_file.schema_arrow.names)}")
print(f"Row groups: {parquet_file.num_row_groups}")

# Display column names and data types
print("\nCOLUMN NAMES AND DATA TYPES:")
print(parquet_file.schema_arrow)

# Read only the first five rows
batch = next(parquet_file.iter_batches(batch_size=5))
df = batch.to_pandas()

print("\nFIRST FIVE ROWS:")
print(df.to_string(index=False))

print("\nDATA INSPECTION COMPLETED")
