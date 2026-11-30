# CS 5110 – Big Data Project

## Project Overview

This project explores data analysis and fundamental big data algorithms using Python. It demonstrates techniques for data manipulation, visualization, frequent itemset mining, clustering, and collaborative filtering.

The project uses multiple datasets to investigate different data mining tasks, including Spotify audio features and MovieLens user ratings.

## Project Objectives

1. **Basic Python Analysis:** Demonstrate data loading, cleaning, manipulation, statistical analysis, and visualization using Python.
2. **Frequent Itemset Mining (Chapter 6):** Implement a k-pass Apriori algorithm to discover frequent itemsets and association rules, experimenting with different support and confidence thresholds.
3. **Clustering (Chapter 7):** Apply and compare clustering techniques to identify patterns and groupings in the data.
4. **Collaborative Filtering (Chapter 9):** Implement user-based collaborative filtering using Pearson correlation to calculate similarities, predict ratings, and generate recommendations.

## Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- PyArrow
- CSV and Parquet data formats

## Project Structure

- `data/`: Dataset storage
- `notebooks/`: Analysis notebooks and algorithm implementations
- `src/`: Reusable Python source code
- `figures/`: Generated visualizations
- `results/`: Experiment outputs and results
- `report/`: Final project report

## Project Components

| File | Description |
|---|---|
| `notebooks/01_basic_python.ipynb` | Basic data manipulation, analysis, and visualization |
| `notebooks/03_clustering.ipynb` | Clustering techniques and comparisons (Chapter 7) |
| `notebooks/04_frequent_itemsets.py` | Custom k-pass Apriori implementation and association rule mining (Chapter 6) |
| `notebooks/05_collaborative_filtering.py` | User-based collaborative filtering using Pearson correlation (Chapter 9) |

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Denim951/big-data-project.git
cd big-data-project
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the project

```bash
code .
```

In VS Code, select `.venv` as your Python interpreter and notebook kernel.

## Datasets

The project uses different datasets for different analyses.

- **Basic Python Analysis:** Uses the Spotify dataset stored at `data/raw/dataset.csv`.
- **Frequent Itemset Mining:** Uses a large Spotify audio-features dataset in Parquet format. The dataset is approximately 4.1 GB and is not stored in the Git repository.
- **Collaborative Filtering:** Uses the MovieLens ratings and movie metadata files (`ratings.csv` and `movies.csv`). These files are currently stored in the repository under data/raw.

Large datasets are kept outside Git to avoid unnecessarily increasing repository size. Users must obtain the required datasets and place them in the expected locations before running the corresponding experiments.

### Large Spotify Dataset (Frequent Itemset Mining)

The frequent itemset mining experiment uses a large Spotify audio-feature dataset stored in Parquet format.

- **Source:** [Spotify Huge Track Analysis Dataset – Hugging Face](https://huggingface.co/datasets/GildasLeDrogoff/spotify-huge-track-analysis-dataset)
- **File:** `spotify-huge-audio-features.parquet`
- **Size:** Approximately 4.3 GB
- **Rows:** 56,277,664
- **Columns:** 27

The dataset is excluded from Git because of its size. Download it from the Hugging Face dataset page and place it in:

```text
data/raw/spotify-huge-audio-features.parquet
```

Alternatively, from the repository's root directory, download it using:

```bash
curl -L -o data/raw/spotify-huge-audio-features.parquet \
"https://huggingface.co/datasets/GildasLeDrogoff/spotify-huge-track-analysis-dataset/resolve/main/spotify-huge-audio-features.parquet"
```

The dataset is licensed under CC BY-NC 4.0. See the dataset page for its terms and attribution requirements.

## Team Members

- Denim Yadav
- Martin Chong
- Shahroz Sabir

## Collaboration

- Each team member should coordinate work on their assigned components.
- Commit and push changes to GitHub regularly.
- Pull the latest changes before starting new work.
- Avoid modifying another team member's files without coordinating first.