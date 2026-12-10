# CS 5110 – Big Data Project: Final Report

**Western Michigan University** · Source code: [`notebooks/`](https://github.com/Denim951/big-data-project/tree/main/notebooks)

We all agree on the following:
| Team member | Contribution |
|---|---:|
| Denim Yadav | 40% |
| Martin dun Jiu Chong | 40% |
| Shahroz Sabir | 20% |

Signed by all members:
Denim Yadav: Denim Yadav   Date signed: 12/09/2026
Martin dun Jiu Chong: Martin dun Jiu Chong   Date signed: 12/09/2026
Shahroz Sabir: Shahroz Sabir   Date signed: 12/09/2026

**Summary of Completed Tasks**

| Task | Max Score | Actual Score |
| --- | --- | --- |
| Basic Python Data Analysis | 20 |  |
| Frequent Itemset Mining (Chapter 6) | 20 |  |
| Clustering (Chapter 7) | 20 |  |
| Collaborative Filtering (Chapter 9) | 20 |  |
| Midpoint Presentation | 20 | 18 |
| **Total** | 100 |  |



## Contents

1. [Introduction](#1-introduction)
2. [Datasets and Preprocessing](#2-datasets-and-preprocessing)
3. [Basic Python Data Analysis](#3-basic-python-data-analysis)
4. [Frequent Itemset Mining (Chapter 6)](#4-frequent-itemset-mining-chapter-6)
5. [Clustering (Chapter 7)](#5-clustering-chapter-7)
6. [Collaborative Filtering (Chapter 9)](#6-collaborative-filtering-chapter-9)

---

## 1. Introduction

This project applies data processing and data mining techniques in Python to real-world datasets. It emphasizes implementing core methods, evaluating them experimentally, and interpreting their behavior and limitations. It has four components:

1. Basic Python data analysis
2. Frequent itemset mining with the Apriori algorithm (Chapter 6)
3. Clustering (Chapter 7)
4. User-based collaborative filtering with Pearson correlation (Chapter 9)

Spotify audio-feature data supports the data analysis and frequent itemset experiments, and MovieLens user ratings support collaborative filtering.

## 2. Datasets and Preprocessing

| Component | Dataset | Format and size |
|---|---|---|
| Basic analysis | Spotify tracks | CSV, about 20 MB; 114,000 records, 114 genres, 21 columns |
| Frequent itemsets | [Spotify Huge Track Analysis Dataset](https://huggingface.co/datasets/GildasLeDrogoff/spotify-huge-track-analysis-dataset) (Hugging Face, CC BY-NC 4.0) | Parquet; 56,277,664 rows, 27 columns, 57 row groups |
| Collaborative filtering | MovieLens ratings plus a movie-titles file | 610 users, 9,724 rated movies, 100,836 ratings |

The Spotify data contains track identifiers, artist, album and track names, popularity, duration, explicit-content status, key, tempo, genre, and the audio features danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness and valence.

All datasets are stored in `data/raw/`, separate from the source code. The small CSV files are tracked in Git; the large Parquet file is excluded from version control and must be downloaded separately, so the code can use consistent relative paths. Preprocessing specific to each component is described in its section.

## 3. Basic Python Data Analysis

This component performs exploratory analysis of the Spotify CSV (114,000 records, 114 genres). The goals were to inspect data quality, examine feature distributions, investigate relationships between numerical variables, and compare genres.

### 3.1 Inspection and Cleaning

- **Index column:** the meaningless `Unnamed: 0` column was removed (21 to 20 columns).
- **Duplicates:** no rows were completely duplicated, but many track IDs repeated. In 15,921 cases the repeated records were consistent except for genre, and in 720 cases they differed only in popularity (artist, album, track name, duration and audio features identical). These repeats are the same track listed under several genres, so they were **retained** to avoid losing legitimate genre associations.
- **Missing values:** one record with missing artist, album and track names was kept rather than filled with invented values.
- **Zero values:** 157 records with zero tempo and one with zero duration were treated as missing for numerical analysis, with the records preserved.

### 3.2 Feature Distributions

Descriptive statistics and histograms showed diverse musical characteristics:

- Danceability is centered around 0.55–0.65, and energy is concentrated toward higher values.
- Most tracks have loudness between about −10 dB and −5 dB, although some recordings are considerably quieter.
- Speechiness and instrumentalness are heavily concentrated near zero, so most records are neither spoken-word nor purely instrumental.
- Acousticness has a wide distribution, liveness is mostly low (suggesting studio recordings), valence is broadly distributed, and tempo is centered around 122 BPM.

![Distributions of Spotify audio features](figures/audio_feature_distributions.png)

### 3.3 Correlation Analysis

Pearson correlations between numerical features showed these strongest relationships:

- **Energy and loudness (0.76):** higher-energy tracks tend to be louder.
- **Energy and acousticness (−0.73):** more acoustic tracks tend to have lower energy.
- **Loudness and acousticness (−0.59):** more acoustic tracks tend to be quieter.
- **Danceability and valence (0.48):** more danceable tracks tend to have higher valence.

Popularity showed only weak linear correlations with individual audio features, so no single feature explains popularity linearly. Popularity likely depends on factors beyond these features, and correlation indicates association, not causation.

![Correlation heatmap of Spotify features](figures/correlation_heatmap.png)

### 3.4 Genre-Level Analysis

Average popularity, energy and danceability were compared across the 114 genres, each with 1,000 records, and visualized as top-ten bar charts:

| Metric | 1st | 2nd | 3rd |
|---|---|---|---|
| Popularity | pop-film (59.28) | k-pop (56.90) | chill (53.65) |
| Energy | death-metal (0.931) | grindcore (0.924) | metalcore (0.914) |
| Danceability | kids (0.779) | chicago-house (0.766) | reggaeton (0.759) |

![Top 10 genres by popularity, energy and danceability](figures/genre_level_comparison.png)

Genres that rank highly in one category do not necessarily rank highly in another. Kids has the highest danceability but relatively low popularity, and death-metal has the highest energy but a considerably lower popularity than the leading genres.

### 3.5 Summary

The analysis showed that repeated track IDs often represent legitimate genre appearances, that energy, loudness and acousticness are strongly related while popularity has only weak linear relationships with single features, and that musical characteristics vary substantially across genres. This provides a foundation for the data mining tasks that follow.

## 4. Frequent Itemset Mining (Chapter 6)

This component implements the Apriori algorithm to find combinations of musical characteristics that commonly occur together and to generate association rules from them, including rules about popularity.

### 4.1 Data and Trait Construction

The Parquet dataset (about 56.3 million records in 57 row groups) is processed one row group at a time to avoid loading it into memory at once. Preprocessing removes records with missing values, filters out invalid tempo or duration values, and removes duplicate track IDs within each row group.

Each record becomes a set of 21 binary traits:

- **16 numerical traits:** eight features (danceability, energy, valence, acousticness, speechiness, liveness, loudness, tempo) are each split into *low* (at or below the one-third quantile) or *high* (at or above the two-thirds quantile), with quantiles computed from a 1% sample of each row group.
- **5 other traits:** *popularity* (at or above the 90th-percentile threshold), *explicit*, *instrumental* (instrumentalness above 0.5), *major key* and *minor key*.

After preprocessing, 39,270,440 records were processed, with 86,702 distinct trait combinations; about 11.1% met the popularity threshold.

### 4.2 Weighted Baskets and the Apriori Implementation

Records sharing an identical trait combination are grouped into one basket whose weight is its record count. This gives 86,702 weighted baskets representing 39,270,440 records, which reduces the baskets to examine while keeping the frequency information needed for support.

Our custom Apriori implementation:

1. counts weighted single traits and keeps those meeting minimum support;
2. combines frequent itemsets into larger candidates;
3. prunes candidates with any infrequent immediate subset;
4. computes weighted support by summing the weights of baskets containing a candidate;
5. repeats until no frequent candidates remain.

Association rules have one antecedent set and a single consequent. Confidence and interest are:

```math
\text{Confidence}(A \rightarrow B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}
```

```math
\text{Interest}(A \rightarrow B) = \text{Confidence}(A \rightarrow B) - \text{Support}(B)
```

### 4.3 Validation

Before running on the full data, the implementation was validated on a sample that can be checked by hand: ten baskets selected at even intervals from the distinct trait combinations, each counted once, containing 21 distinct items (meeting the requirement of at least 10 baskets and 15 items). With a minimum support of 3 baskets and minimum confidence of 70%:

| Pass | Candidates checked | Frequent itemsets kept |
|---:|---:|---:|
| 1 | – | 17 single traits |
| 2 | 136 | 21 |
| 3 | 7 | 4 |
| 4 | 0 | 0 |

This is the expected Apriori behavior: pass 2 checked every pair of the 17 frequent traits (17 × 16 / 2 = 136), pruning reduced pass 3 to 7 candidates, and the algorithm stopped when no larger candidates remained. The resulting rules are small enough to verify by counting the ten baskets directly.

### 4.4 Support and Confidence Experiments

| Minimum support | Frequent itemsets | Rules at 90% confidence | Rules at 70% confidence | Rules at 50% confidence |
|---|---:|---:|---:|---:|
| 10% | 166 | 2 | 44 | 129 |
| 5% | 574 | 43 | 365 | 916 |
| 3% | 1,254 | 184 | 1,095 | 2,425 |

Lowering minimum support finds more frequent combinations (166 itemsets at 10% versus 1,254 at 3%), and lowering the confidence requirement yields more rules (at 5% support, 43 rules at 90% confidence versus 916 at 50%). Stricter thresholds give fewer, more selective patterns, while lower thresholds reveal more possible associations.

### 4.5 Strongest Association Rules

With 5% minimum support and 70% minimum confidence, the strongest rules all have *low energy* as the consequent:

| Antecedent | Confidence |
|---|---:|
| High acousticness, low loudness, low speechiness, low valence | 97% |
| High acousticness, low danceability, low loudness, low speechiness | 96% |
| High acousticness, low danceability, low loudness, low valence, major key | 95% |
| High acousticness, low loudness, low tempo, low valence | 95% |
| High acousticness, low liveness, low loudness | 95% |

High acousticness together with low loudness consistently implies low energy; for example, 97% of records with the first combination also have the low-energy trait. Such combined patterns may be less apparent when features are examined individually.

### 4.6 Associations with Popularity

A separate experiment used popularity as the consequent, with minimum support lowered to 1% to find less frequent combinations. The baseline popularity rate is 11.1%.

| Antecedent | Popularity confidence |
|---|---:|
| High danceability, high loudness | 17% |
| High danceability, high loudness, low acousticness | 17% |
| High danceability, high energy, high loudness | 17% |
| High danceability, high loudness, high valence | 17% |
| High danceability, high energy, high loudness, high valence | 16% |
| High loudness, high speechiness | 16% |

Combinations involving high danceability and high loudness are associated with a higher popularity rate (about 17%) than the 11.1% baseline. These are patterns in the data and do not show that any characteristic causes popularity.

### 4.7 Summary and Limitations

A custom weighted Apriori implementation, first validated on 10 baskets with 21 items, was applied to more than 39 million Spotify records. Weighted baskets cut the number of transactions examined while retaining frequency information. The experiments showed how support and confidence thresholds shape the results, found strong links between high acousticness, low loudness and low energy, and found a higher popularity rate for combinations with high danceability and high loudness.

Limitations:

- each feature was simplified into high and low categories, so differences within the middle range were not captured;
- popularity is a single snapshot in time;
- duplicate track IDs were removed only within each row group, so a few repeated tracks may remain;
- association rules show co-occurrence, not causation.

## 5. Clustering (Chapter 7)

> [!NOTE]
> **Placeholder:** the clustering section is to be added here by the team member responsible. Suggested length: about 1 to 1.5 pages.

## 5. Clustering (Chapter 7)

The third component of the project applies clustering techniques to identify groups of tracks with similar audio characteristics within the Spotify dataset. The objective is to discover meaningful patterns without relying on predefined genre labels and examine the effectiveness and computational performance of different clustering algorithms.

The experiment compares three clustering methods: K-means, agglomerative hierarchical clustering (AHC), and CURE (Clustering Using REpresentatives).

### 5.1 Dataset and Preprocessing

The clustering experiment uses the large Spotify audio-feature dataset stored in Parquet format, containing 56,277,664 records and 27 columns.

The implementation samples records from each Parquet row group to reduce memory requirements. Records containing missing values, invalid tempo or duration values, and duplicate track identifiers are removed. A final sample of 100,000 unique tracks is selected for the experiment.

Ten numerical audio features are used:

- Duration
- Tempo
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence

Duration is log-transformed to reduce the influence of extremely long recordings. All selected features are then standardized to prevent differences in measurement scales from disproportionately influencing distance calculations.

### 5.2 Clustering Algorithm Implementation

The experiment implements three clustering algorithms using Python.

- **K-means:** Groups data points by minimizing squared distances between observations and their corresponding cluster centroids.
- **Agglomerative hierarchical clustering:** Progressively merges clusters using Ward linkage, which minimizes increases in within-cluster variance.
- **CURE:** Represents clusters using multiple representative points. The implementation uses five representative points and a compression parameter of 0.8.

K-means and hierarchical clustering are implemented using scikit-learn, while CURE is implemented using PyClustering.

### 5.3 Selection of the Number of Clusters

To determine an appropriate number of clusters, K-means is evaluated on 10,000 standardized tracks using values of k ranging from 2 to 10.

The elbow method and silhouette score are used to examine cluster cohesion and separation.

| Number of clusters (k) | Inertia | Silhouette score |
|---|---:|---:|
| 2 | 77,748 | 0.228 |
| 3 | 65,282 | **0.263** |
| 4 | 59,717 | 0.189 |
| 5 | 55,281 | 0.187 |
| 6 | 51,174 | 0.181 |
| 7 | 48,264 | 0.180 |
| 8 | 46,042 | 0.182 |
| 9 | 44,121 | 0.177 |
| 10 | 42,560 | 0.174 |

Although inertia continues to decrease as the number of clusters increases, the highest silhouette score is obtained when k equals three.

Based on these results, three clusters are selected for the remaining experiments.

### 5.4 Experimental Evaluation

To provide a direct comparison, all three clustering algorithms are evaluated using the same sample of 1,000 tracks.

| Method | Silhouette | Davies-Bouldin | Time (s) |
|---|---:|---:|---:|
| K-means | 0.266 | 1.379 | 0.03 |
| Hierarchical | 0.243 | 1.400 | 0.08 |
| CURE | 0.328 | 0.864 | 30.41 |

The resulting cluster sizes are summarized below.

| Method | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---:|---:|---:|
| K-means | 598 | 257 | 145 |
| Hierarchical | 622 | 260 | 118 |
| CURE | 992 | 4 | 4 |

Although CURE achieves the highest silhouette score and lowest Davies-Bouldin index, it assigns 992 of the 1,000 tracks to a single cluster. This limits its usefulness for identifying broad groups of audio characteristics.

K-means and hierarchical clustering produce more distributed groups and require considerably less computational time under the tested implementations.

The Adjusted Rand Index (ARI) is also calculated to examine agreement between the clustering methods.

| Algorithm comparison | ARI |
|---|---:|
| K-means and hierarchical | 0.761 |
| K-means and CURE | 0.012 |
| Hierarchical and CURE | 0.002 |

The results demonstrate substantial agreement between K-means and hierarchical clustering, while CURE produces considerably different cluster assignments.

### 5.5 Computational Performance

Additional experiments examine the performance of K-means and hierarchical clustering on larger samples.

| Method | Sample size | Silhouette | Time (s) |
|---|---:|---:|---:|
| K-means | 100,000 | 0.257 | 2.1 |
| Hierarchical | 10,000 | 0.227 | 6.9 |

K-means processes 100,000 tracks in approximately 2.1 seconds, while hierarchical clustering requires approximately 6.9 seconds for 10,000 tracks.

Although the sample sizes differ, the observed results demonstrate the computational advantages of K-means under the tested conditions.

Principal Component Analysis (PCA) is used to visualize the K-means clusters in two dimensions. A dendrogram is also generated to illustrate the hierarchical relationships between tracks.

### 5.6 Clustering Results

The K-means algorithm is applied to the complete experimental sample of 100,000 tracks, producing three broad audio groups.

| Audio group | Number of tracks | Percentage |
|---|---:|---:|
| Energetic | 61,695 | 61.695% |
| Acoustic and instrumental | 24,395 | 24.395% |
| Speech-dominant | 13,910 | 13.910% |
| **Total** | **100,000** | **100%** |

Selected average audio characteristics are summarized below.

| Audio feature | Energetic | Acoustic | Speech-dominant |
|---|---:|---:|---:|
| Tempo | 124.51 | 106.56 | 111.57 |
| Danceability | 0.62 | 0.39 | 0.67 |
| Energy | 0.68 | 0.21 | 0.35 |
| Loudness | -7.66 | -18.98 | -16.24 |
| Speechiness | 0.11 | 0.06 | 0.89 |
| Acousticness | 0.24 | 0.83 | 0.51 |
| Instrumentalness | 0.14 | 0.54 | 0.00 |

The resulting clusters demonstrate several distinct audio patterns:

- **Energetic:** Tracks with higher energy, loudness, and tempo.
- **Acoustic and instrumental:** Tracks with higher acousticness and instrumentalness, along with lower energy.
- **Speech-dominant:** Tracks with substantially higher speechiness, suggesting the possible presence of spoken-word recordings and podcasts.

The acoustic cluster also reflects the relationship between high acousticness, low loudness, and low energy identified during the frequent itemset mining experiment.

### 5.7 Summary of Findings

The clustering experiment successfully evaluates three unsupervised learning algorithms using Spotify audio-feature data. The initial evaluation identifies three clusters as an appropriate choice based on the silhouette score.

Although CURE achieves stronger internal evaluation scores, its highly imbalanced cluster distribution limits its usefulness for the objective of this experiment. K-means provides a more practical combination of computational efficiency and interpretable cluster assignments.

These results have several limitations. The silhouette scores indicate overlapping clusters, and the resulting groups represent audio characteristics rather than verified music genres. Additionally, the experiment uses a sample of 100,000 tracks rather than clustering the entire original dataset, and computational measurements are obtained from individual runs on one machine.

Overall, this experiment demonstrates how clustering techniques can identify meaningful patterns within audio-feature data and how different algorithms vary in computational performance, cluster distribution, and interpretability.



## 6. Collaborative Filtering (Chapter 9)

This component implements user-based collaborative filtering on MovieLens ratings (610 users, 9,724 rated movies, 100,836 ratings): find users with similar preferences, use their ratings to predict ratings for unrated movies, and recommend movies by predicted rating. Ratings are stored in a user-to-movie dictionary, with a separate file providing movie titles.

### 6.1 User Similarity

Similarity between two users is the Pearson correlation over the movies both have rated. At least five commonly rated movies are required; otherwise similarity is set to zero. Each user's average rating is computed over all of their rated movies, and the correlation uses deviations from these averages. Only users with positive similarity are neighbors, sorted from most to least similar.

### 6.2 Rating Prediction

To predict user $u$'s rating of movie $i$, the top $k$ similar users who rated $i$ are used, written $N_k(u,i)$. Here $s(u,v)$ is the similarity between users, $r_{v,i}$ is neighbor $v$'s rating of movie $i$, and $\bar r_u$ is user $u$'s average rating. Two methods are compared.

**Method 1: similarity-weighted average**

```math
\hat r_{u,i} = \frac{\sum_{v \in N_k(u,i)} s(u,v)\, r_{v,i}}{\sum_{v \in N_k(u,i)} s(u,v)}
```

**Method 2: mean-adjusted weighted average.** This adds the neighbors' weighted deviations from their own averages to the target user's average, which accounts for users who rate generally higher or lower than others.

```math
\hat r_{u,i} = \bar r_u + \frac{\sum_{v \in N_k(u,i)} s(u,v)\,(r_{v,i} - \bar r_v)}{\sum_{v \in N_k(u,i)} s(u,v)}
```

If no suitable neighbor has rated the movie, the prediction falls back to the target user's average rating.

### 6.3 Experimental Evaluation

The similarity and prediction functions were first tested on a small example with 10 users and 10 movies. For the full experiment, 500 users were randomly selected and one rating was temporarily removed from each, giving a test set of 500 ratings. The predictions were compared with the actual ratings using root mean squared error (lower is better):

```math
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat r_i - r_i)^2}
```

| Method | Neighbors ($k$) | RMSE |
|---|---:|---:|
| User-average baseline | — | 0.976 |
| Similarity-weighted average | 10 | 1.006 |
| Similarity-weighted average | 20 | 0.991 |
| Similarity-weighted average | 50 | 0.990 |
| Mean-adjusted weighted average | 10 | 0.932 |
| Mean-adjusted weighted average | 20 | **0.917** |
| Mean-adjusted weighted average | 50 | 0.920 |

The plain similarity-weighted average is worse than the user-average baseline for all three neighbor settings, while the mean-adjusted method has lower RMSE for all of them. The best result is the mean-adjusted method with 20 neighbors (RMSE 0.917), about 6.0% better than the 0.976 baseline. More neighbors did not necessarily help: 50 neighbors was slightly worse than 20.

### 6.4 Movie Recommendations

The system also generates recommendations. For MovieLens user 1, candidates are collected from the 20 most similar users, excluding movies user 1 has already rated, and a candidate must have been rated by at least three neighbors. Predicted scores use similarity-weighted averages. The top five are:

| Recommended movie | Predicted rating |
|---|---:|
| Sixth Sense, The (1999) | 4.8 |
| Spider-Man 2 (2004) | 4.7 |
| The Imitation Game (2014) | 4.6 |
| Star Trek: First Contact (1996) | 4.5 |
| Shawshank Redemption, The (1994) | 4.4 |

### 6.5 Summary

User-based collaborative filtering with Pearson similarity improved rating predictions when differences in individual users' rating behavior were taken into account: the mean-adjusted method outperformed both the plain weighted average and the user-average baseline, with the lowest RMSE of 0.917 at 20 neighbors (about 6.0% better than the baseline). The recommendation experiment showed how ratings from similar users identify movies a target user has not yet rated.