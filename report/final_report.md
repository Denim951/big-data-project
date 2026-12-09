# CS 5110 – Big Data Project

## 1. Introduction

The increasing volume and complexity of digital data have created a need for efficient methods to process, analyze, and extract meaningful information from large datasets. Big data techniques help identify patterns, relationships, and trends that may not be apparent through basic data inspection alone. This project explores several data processing and data mining techniques using Python, with an emphasis on practical implementation and experimental evaluation.

The project consists of four technical components: basic data analysis, frequent itemset mining, clustering, and collaborative filtering. Each component addresses a different aspect of data analysis and demonstrates how computational techniques can be applied to real-world datasets.

The first component focuses on basic Python data analysis, including data loading, cleaning, manipulation, statistical exploration, and visualization. The second component implements the Apriori algorithm to identify frequent combinations of attributes and generate association rules. The third component applies clustering techniques to discover groups and patterns within data. The fourth component implements user-based collaborative filtering using Pearson correlation to measure similarity between users, predict ratings, and generate recommendations.

Different datasets are used according to the requirements of each component. Spotify audio-feature data supports the data analysis and frequent itemset mining experiments, while MovieLens user-rating data supports the collaborative filtering experiment. This allows the project to explore different data mining approaches across distinct application domains.

The overall objective is to understand the implementation, behavior, and practical limitations of these techniques through experimentation. Rather than relying exclusively on prebuilt algorithms, the project emphasizes implementing core methods, evaluating their results, and interpreting their performance.

## 2. Dataset Description and Preprocessing

This project uses multiple datasets to demonstrate data analysis and data mining techniques across different types of data. Spotify track data is used for basic Python analysis and frequent itemset mining, while MovieLens rating data is used for collaborative filtering.

### 2.1 Spotify Dataset for Basic Python Analysis

The basic Python analysis uses a CSV dataset containing Spotify track information and audio features. The dataset includes fields such as track identifiers, artist names, album names, track names, popularity, duration, explicit-content status, musical key, tempo, and audio characteristics. The audio features include danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, and valence. Each record also contains a track genre.

The file is approximately 20 MB. An initial inspection confirmed that the dataset contains an additional index column named `Unnamed: 0`, which is not a meaningful feature and should be excluded from analysis. The remaining columns provide information for examining track characteristics, comparing genres, calculating descriptive statistics, and creating visualizations.

### 2.2 Spotify Dataset for Frequent Itemset Mining

Frequent itemset mining uses a larger Spotify audio-feature dataset stored in Parquet format. The file contains 56,277,664 rows and 27 columns, organized into 57 row groups. In addition to track and artist metadata, it contains popularity measures and numerical audio features such as tempo, danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, and valence.

The frequent itemset implementation uses selected attributes to construct binary traits. Numerical audio features are categorized into high and low values using thresholds calculated from a sample of the data. Other attributes, including explicit status and musical mode, are represented as categorical traits. Track popularity is also converted into a binary trait to support the analysis of associations between audio characteristics and popularity.

The preprocessing procedure removes records with missing values, filters out records with invalid tempo or duration values, and removes duplicate track identifiers within each processed row group. The resulting traits are represented as combinations that can be counted and used as weighted baskets by the Apriori algorithm.

The dataset was obtained from the [Spotify Huge Track Analysis Dataset](https://huggingface.co/datasets/GildasLeDrogoff/spotify-huge-track-analysis-dataset), hosted on Hugging Face. The dataset is distributed under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license.

### 2.3 MovieLens Dataset for Collaborative Filtering

The collaborative filtering component uses the MovieLens rating dataset. It contains user ratings associated with movies, along with a separate movie metadata file containing movie titles. The experiment uses 610 users, 9,724 distinct rated movies, and 100,836 ratings.

The ratings are loaded into a user-to-movie structure so that the implementation can identify movies rated by multiple users and calculate user similarity. Pearson correlation is used to measure similarity between users based on commonly rated movies. The implementation then uses neighboring users' ratings to predict missing ratings and generate recommendations.

A held-out evaluation is performed by temporarily removing selected ratings, predicting their values, and comparing the predictions with the actual ratings using root mean squared error (RMSE).

### 2.4 Dataset Storage

The datasets are stored in the project's data/raw/ directory, separate from the source code. The smaller CSV datasets are tracked in Git, while the larger Parquet file is excluded from version control because of its size and must be downloaded separately. This arrangement allows the project code to use a consistent relative file path without requiring the large dataset to be uploaded to GitHub.

## 3. Basic Python Data Analysis

The first component of the project uses Python to perform exploratory data analysis on a Spotify dataset containing 114,000 records across 114 music genres. The objective is to inspect the dataset, identify data quality issues, examine audio-feature distributions, investigate relationships between numerical variables, and compare musical characteristics across genres.

### 3.1 Exploratory Data Inspection and Cleaning

The analysis begins by examining the dataset's structure, column types, missing values, and duplicate records. The original dataset contains 21 columns, including track identifiers, artist and album information, popularity, duration, and several numerical audio features.

An initial inspection identified an additional sequential index column, `Unnamed: 0`, which does not provide meaningful information for the analysis and was removed.

The duplicate-record investigation found no completely duplicated rows. However, multiple records shared the same track ID. Further examination showed that these repeated IDs generally represent tracks associated with different genres rather than redundant records.

Specifically, 15,921 duplicated track IDs had consistent information across the examined columns except for genre. Another 720 duplicated IDs differed only in popularity, while their artist, album, track name, duration, and audio features remained identical. Therefore, the repeated track IDs were retained because removing them could eliminate legitimate genre associations.

The cleaning process also identified one record with missing artist, album, and track names. These values were retained rather than replaced with invented information. Zero values in tempo and duration were treated as missing values for numerical analysis, while the original records were preserved.

### 3.2 Descriptive Statistical Analysis and Feature Distributions

Descriptive statistics were calculated to examine the central tendencies, variability, and distributions of the numerical variables. Histograms were also generated to visualize the distribution of the audio features.

Several patterns emerged:

- **Danceability and energy:** Danceability is generally centered around 0.55–0.65, while energy is concentrated toward higher values.
- **Loudness:** Most tracks have loudness values between approximately -5 dB and -10 dB, although some recordings are considerably quieter.
- **Speechiness and instrumentalness:** Both features are heavily concentrated near zero, indicating that most records are not primarily spoken-word or purely instrumental recordings.
- **Acousticness and liveness:** Acousticness has a wide distribution, while liveness is concentrated toward lower values, suggesting that most recordings are more consistent with studio recordings than live performances.
- **Valence and tempo:** Valence is broadly distributed, and tempo is centered around approximately 122 beats per minute (BPM).

Overall, the distributions indicate that the dataset contains diverse musical characteristics, with a tendency toward moderately danceable, relatively energetic tracks and lower speechiness and instrumentalness.

### 3.3 Correlation Analysis

Pearson correlation coefficients were calculated to examine linear relationships between numerical audio features. The coefficients range from -1 to +1, where positive values indicate positive relationships and negative values indicate inverse relationships.

The strongest observed relationships include:

- **Energy and loudness (0.76):** A strong positive correlation indicates that higher-energy tracks tend to have higher loudness levels, represented by less negative decibel values.
- **Energy and acousticness (-0.73):** A strong negative correlation suggests that tracks with higher acousticness tend to have lower energy.
- **Loudness and acousticness (-0.59):** A moderate-to-strong negative relationship indicates that more acoustic tracks tend to have lower loudness levels.
- **Danceability and valence (0.48):** A moderate positive relationship suggests that more danceable tracks tend to have higher valence scores.

Popularity showed relatively weak linear correlations with individual audio features. This suggests that no single examined audio feature strongly explains track popularity through a linear relationship.

These results demonstrate that some audio characteristics are closely associated with one another, while popularity likely depends on factors beyond individual audio features. Correlation indicates association rather than causation.

### 3.4 Genre-Level Analysis

The final part of the analysis compares average popularity, energy, and danceability across the 114 genres. Each genre contains 1,000 records in this analysis, providing equally sized groups for comparison.

The results reveal notable differences between genres:

- **Popularity:** Pop-film has the highest average popularity score of 59.28, followed by K-pop at 56.90 and chill at 53.65.
- **Energy:** Death-metal has the highest average energy score at 0.931, followed by grindcore at 0.924 and metalcore at 0.914.
- **Danceability:** Kids has the highest average danceability score at 0.779, followed by chicago-house at 0.766 and reggaeton at 0.759.

Three horizontal bar charts were created to visualize the top ten genres for each metric. These visualizations highlight that genres ranking highly in one category do not necessarily rank highly in another. For example, kids has the highest average danceability but relatively low popularity, while death-metal has the highest average energy but a considerably lower average popularity score than the leading genres.

### 3.5 Summary of Findings

The basic Python analysis provided an overview of the Spotify dataset's quality, distributions, correlations, and genre-level characteristics. The duplicate investigation showed that repeated track IDs often represent legitimate appearances across genres and should not automatically be treated as redundant records.

The correlation analysis identified strong relationships between energy, loudness, and acousticness, while popularity showed relatively weak linear relationships with individual audio features. The genre-level comparisons further demonstrated that musical characteristics vary substantially across genres and that popularity, energy, and danceability measure different aspects of music.

This exploratory analysis establishes a foundation for the project's subsequent data mining tasks by identifying meaningful patterns and relationships within the Spotify dataset.

## 4. Frequent Itemset Mining (Chapter 6)

The second component of the project implements the Apriori algorithm to identify frequent combinations of musical characteristics in the Spotify dataset. The objective is to discover associations between audio features, track characteristics, and popularity. Rather than examining individual features independently, frequent itemset mining identifies combinations of traits that commonly occur together and generates association rules from those combinations.

### 4.1 Dataset and Preprocessing

This experiment uses a large Spotify audio-feature dataset stored in Parquet format. The dataset contains approximately 56.3 million records organized into 57 row groups. The implementation processes the data row group by row group to avoid loading the entire dataset into memory simultaneously.

The preprocessing procedure removes records containing missing values and filters out records with invalid tempo or duration values. Duplicate track identifiers are also removed within each processed row group.

To convert numerical and categorical attributes into a format suitable for frequent itemset mining, the implementation constructs 21 binary traits.

Eight numerical audio features are used:

- Danceability
- Energy
- Valence
- Acousticness
- Speechiness
- Liveness
- Loudness
- Tempo

For each numerical feature, the implementation calculates the one-third and two-thirds quantiles from a sample containing 1% of each row group. Values at or below the lower threshold are categorized as low, while values at or above the upper threshold are categorized as high. This produces 16 binary traits.

Five additional traits represent other track characteristics:

- Popularity: tracks at or above the 90th-percentile popularity threshold.
- Explicit: whether a track is marked as explicit.
- Instrumental: whether instrumentalness exceeds 0.5.
- Major key: whether the musical mode is major.
- Minor key: whether the musical mode is minor.

The resulting representation allows each record to be described by a combination of binary characteristics.

After preprocessing, the implementation processed 39,270,440 records and identified 86,702 distinct trait combinations. Approximately 11.1% of the processed records met the popularity threshold.

### 4.2 Weighted Basket Construction

Instead of storing every record as an individual transaction, the implementation groups records that share identical combinations of binary traits.

Each distinct combination becomes a basket, and its corresponding record count is stored as a weight. This reduces the number of baskets that the Apriori algorithm must examine while preserving the frequency information needed for support calculations.

The resulting dataset contains 86,702 distinct weighted baskets representing 39,270,440 processed records.

### 4.3 Apriori Algorithm Implementation

The project implements a custom version of the Apriori algorithm in Python. The algorithm identifies frequent itemsets by progressively generating larger combinations of traits and evaluating their weighted support.

The implementation follows these steps:

1. **Generate frequent single-item sets:** Count the weighted frequency of each individual trait and retain those meeting the minimum support threshold.
2. **Generate candidate itemsets:** Combine previously frequent itemsets to construct larger candidate combinations.
3. **Apply candidate pruning:** Reject candidates if any of their immediate subsets are not frequent.
4. **Calculate weighted support:** Examine the baskets and sum their weights whenever they contain a candidate itemset.
5. **Repeat:** Continue generating larger itemsets until no additional frequent candidates remain.

After identifying frequent itemsets, the implementation generates association rules. Each rule contains an antecedent (left-hand side) and a single consequent (right-hand side).

The confidence of a rule measures how frequently the consequent appears among records containing the antecedent:

```math
\text{Confidence}(A \rightarrow B) =
\frac{\text{Support}(A \cup B)}{\text{Support}(A)}
```

The implementation also calculates interest by subtracting the overall support of the consequent from the rule's confidence. This provides an indication of how much more frequently the consequent occurs when the antecedent is present compared with its overall frequency.

### 4.4 Validation

Before running the algorithm on the full dataset, the implementation was validated on a small sample that can be checked by hand. Ten baskets were selected at even intervals from the list of distinct trait combinations, and each was counted once. Together, these ten baskets contain 21 distinct items, which meets the requirement of at least 10 baskets and 15 items.

The algorithm was run on this sample with a minimum support of 3 baskets and a minimum confidence of 70%:

| Pass | Candidates checked | Frequent itemsets kept |
|---|---:|---:|
| 1 | – | 17 single traits |
| 2 | 136 | 21 |
| 3 | 7 | 4 |
| 4 | 0 | 0 |

The pass counts show the expected Apriori behavior. In pass 2, the algorithm checked every pair of the 17 frequent traits (17 × 16 / 2 = 136). Pruning reduced pass 3 to only 7 candidates, and the algorithm stopped once no larger candidates remained. The generated rules are small enough to be checked by counting the ten baskets directly. After this validation, the implementation was applied to the full dataset.

### 4.5 Experimental Evaluation

Following the validation, the algorithm was evaluated using three minimum support thresholds: 10%, 5%, and 3%. For each threshold, the number of frequent itemsets and association rules was examined at confidence levels of 90%, 70%, and 50%.

The results are summarized below.

| Minimum support | Frequent itemsets | Rules at 90% confidence | Rules at 70% confidence | Rules at 50% confidence |
|---|---:|---:|---:|---:|
| 10% | 166 | 2 | 44 | 129 |
| 5% | 574 | 43 | 365 | 916 |
| 3% | 1,254 | 184 | 1,095 | 2,425 |

The results demonstrate that lowering the minimum support threshold allows the algorithm to identify more frequent combinations. At a 10% threshold, only 166 frequent itemsets were identified, compared with 1,254 at a 3% threshold.

Similarly, lowering the confidence requirement increases the number of generated association rules. For example, at 5% minimum support, the number of rules increases from 43 at 90% confidence to 916 at 50% confidence.

These results illustrate the trade-off between stricter thresholds, which produce fewer and more selective patterns, and lower thresholds, which reveal a larger number of possible associations.

### 4.6 Strongest Association Rules

Using a 5% minimum support threshold and a minimum confidence of 70%, the implementation identified several strong relationships between audio characteristics.

Some of the strongest rules were:

| Antecedent | Consequent | Confidence |
|---|---|---:|
| High acousticness, low loudness, low speechiness, low valence | Low energy | 97% |
| High acousticness, low danceability, low loudness, low speechiness | Low energy | 96% |
| High acousticness, low danceability, low loudness, low valence, major key | Low energy | 95% |
| High acousticness, low loudness, low tempo, low valence | Low energy | 95% |
| High acousticness, low liveness, low loudness | Low energy | 95% |

The strongest rules consistently associate high acousticness and low loudness with low energy. For example, the first rule indicates that 97% of records containing the specified combination of characteristics also have the low-energy trait.

These findings suggest that combinations of audio features can reveal meaningful patterns that may not be as apparent when examining individual features separately.

### 4.7 Associations with Track Popularity

A separate experiment examined association rules with popularity as the consequent. For this analysis, the minimum support threshold was reduced to 1% to identify less frequent combinations associated with popular tracks.

The baseline popularity rate across the processed dataset was 11.1%.

Some of the strongest popularity-related rules included:

| Antecedent | Popularity confidence |
|---|---:|
| High danceability, high loudness | 17% |
| High danceability, high loudness, low acousticness | 17% |
| High danceability, high energy, high loudness | 17% |
| High danceability, high loudness, high valence | 17% |
| High danceability, high energy, high loudness, high valence | 16% |
| High loudness, high speechiness | 16% |

The results show that combinations involving high danceability and high loudness are associated with a higher popularity rate than the overall baseline. The strongest combinations achieved approximately 17% confidence, compared with the baseline of 11.1%.

However, these associations do not establish that particular audio characteristics cause a track to become popular. They indicate patterns within the dataset and suggest that popularity is associated with combinations of musical characteristics rather than a single feature.

### 4.8 Summary of Findings

The frequent itemset mining experiment successfully applied a custom weighted Apriori implementation to more than 39 million processed Spotify records. The implementation was first validated on 10 baskets with 21 items before being applied to the full dataset. By grouping identical trait combinations into weighted baskets, the implementation reduced the number of transactions examined while retaining their frequency information.

The experimental results demonstrated how minimum support and confidence thresholds affect the number of frequent itemsets and association rules. Strong associations were identified between high acousticness, low loudness, and low energy. The popularity analysis also found that combinations involving high danceability and high loudness had a higher popularity rate than the overall baseline.

These results have several limitations. Each audio feature was simplified into high and low categories, so differences within the middle range were not captured. Popularity reflects a single snapshot in time, and duplicate track identifiers were removed only within each row group, so a small number of repeated tracks may remain. Finally, association rules describe patterns that occur together in the data; they do not show that any audio characteristic causes a track to become popular.

Overall, this experiment demonstrates how frequent itemset mining can uncover relationships among multiple audio characteristics and provide insights into patterns associated with track popularity.

## 5. Clustering (Chapter 7)

The third component of the project applies clustering techniques to identify groups of tracks with similar audio characteristics within the Spotify dataset. The objective is to discover meaningful patterns in the data without relying on predefined genre labels and to examine the effectiveness and computational performance of different clustering algorithms.

The experiment compares three clustering methods: K-means, agglomerative hierarchical clustering (AHC), and CURE (Clustering Using REpresentatives). Each method uses a different approach to grouping data points. The implementation evaluates these methods based on clustering quality, cluster distribution, computational efficiency, and their suitability for large-scale data analysis.

### 5.1 Dataset and Preprocessing

The clustering experiment uses the large Spotify audio-feature dataset stored in Parquet format. The original dataset contains 56,277,664 records and 27 columns, organized into 57 row groups.

Since multiple records may correspond to the same track, DuckDB is used to group records by track identifier and aggregate their numerical audio characteristics. This process produces 39,283,820 unique tracks, removing approximately 30.2% of repeated records.

Ten numerical audio features are selected for the clustering experiment:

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

These features describe different aspects of a track's audio characteristics and provide a numerical representation suitable for distance-based clustering.

Before applying the clustering algorithms, duration is transformed using a logarithmic transformation to reduce the influence of extremely long recordings. The numerical features are then standardized using a scaler fitted on a sample of 100,000 unique tracks.

Standardization is necessary because the selected features have different measurement scales. For example, tempo is measured in beats per minute, loudness is measured in decibels, and several other audio features range between zero and one. Without standardization, features with larger numerical ranges could have a disproportionate influence on distance calculations.

### 5.2 Clustering Algorithm Implementation

The experiment implements three clustering algorithms using Python. K-means and agglomerative hierarchical clustering are implemented using the scikit-learn library, while CURE is implemented using the PyClustering library.

**1. K-means clustering**

K-means partitions data points into a predefined number of clusters by assigning each point to its nearest cluster centroid. The algorithm repeatedly updates the cluster assignments and centroids to minimize the sum of squared distances between data points and their corresponding centroids.

The implementation uses K-means++ initialization and multiple initialization runs to reduce the influence of unfavorable initial centroid selections.

**2. Agglomerative hierarchical clustering**

Agglomerative hierarchical clustering begins by treating each data point as an individual cluster. The algorithm progressively merges clusters until the desired number of clusters is obtained.

The implementation uses Ward linkage, which selects cluster merges that minimize the increase in within-cluster variance. A dendrogram is also generated to visualize the hierarchical relationships between groups of tracks.

**3. CURE clustering**

Unlike K-means, which represents each cluster using a single centroid, CURE uses multiple representative points to describe the distribution of a cluster.

These representative points are moved toward the cluster center using a compression parameter. This approach is designed to accommodate clusters with different shapes and reduce the influence of extreme observations.

The experiment evaluates different numbers of representative points and compression values to examine how these parameters affect clustering results.

### 5.3 Selection of the Number of Clusters

Before comparing the three clustering algorithms, an experiment is performed to determine an appropriate number of clusters.

K-means is applied to a sample of 10,000 standardized tracks using values of k ranging from 2 to 15. Two evaluation methods are used:

- **Elbow method:** Examines the reduction in within-cluster squared distances as the number of clusters increases.
- **Silhouette score:** Measures how closely each data point belongs to its assigned cluster compared with neighboring clusters.

A higher silhouette score generally indicates greater cohesion within clusters and better separation between clusters.

Selected results from the experiment are summarized below.

| Number of clusters (k) | Silhouette score |
|---|---:|
| 2 | 0.2481 |
| 3 | **0.2836** |
| 4 | 0.1738 |
| 5 | 0.1663 |
| 6 | 0.1707 |

The highest silhouette score is obtained when k equals three. Increasing the number of clusters beyond three results in lower silhouette scores, suggesting that additional clusters do not improve the separation of the data under the selected feature representation.

Based on these results, three clusters are selected for the remaining experiments.

### 5.4 Experimental Evaluation

To provide a direct comparison between the three clustering methods, each algorithm is evaluated using the same sample of 1,000 tracks and the same standardized audio features.

The experiment examines the silhouette score, Davies-Bouldin index, and the number of tracks assigned to each cluster. A lower Davies-Bouldin index generally indicates better separation relative to within-cluster dispersion.

The results are summarized below.

| Method | Silhouette score | Davies-Bouldin index | Cluster sizes |
|---|---:|---:|---|
| K-means | 0.275 | 1.391 | 713, 204, 83 |
| Hierarchical clustering | 0.264 | 1.252 | 816, 114, 70 |
| CURE | 0.325 | 0.715 | 997, 2, 1 |

The results show that CURE achieves the highest silhouette score and the lowest Davies-Bouldin index. However, further examination of the cluster distribution reveals that 997 of the 1,000 tracks are assigned to a single cluster, while the remaining three tracks are distributed across two very small clusters.

To investigate this behavior, nine combinations of representative-point counts and compression parameters are evaluated. Although some configurations improve the internal evaluation scores, all tested configurations produce highly imbalanced clusters.

K-means and hierarchical clustering produce more distributed groups. K-means also requires less computational time than CURE under the tested implementations.

These findings demonstrate that internal evaluation metrics should not be considered independently of cluster distribution and the objective of the analysis. Although CURE achieves stronger numerical scores, K-means produces more useful groups for identifying broad audio characteristics within the Spotify dataset.

### 5.5 Scalability Evaluation

Following the comparison of the three clustering algorithms, additional experiments are performed to examine the scalability of K-means.

The implementation trains K-means on progressively larger samples, beginning with 100,000 tracks and increasing to five million tracks. Training time and silhouette scores are recorded to examine how computational performance and clustering quality change as the dataset increases in size.

| Number of training tracks | Training time (seconds) | Silhouette score |
|---|---:|---:|
| 100,000 | 0.90 | 0.2768 |
| 250,000 | 2.46 | 0.2809 |
| 500,000 | 4.20 | 0.2796 |
| 1,000,000 | 8.09 | 0.2770 |
| 5,000,000 | 34.77 | 0.2775 |

The results show that training time increases as the number of tracks increases. However, the silhouette score remains relatively stable at approximately 0.28 across the different sample sizes.

The experiment also evaluates MiniBatch K-means as an alternative approach for reducing computational requirements. At 100,000 tracks, MiniBatch K-means is approximately 3.2 times faster than standard K-means while producing a similar silhouette score.

However, at one million tracks, MiniBatch K-means produces a silhouette score of approximately 0.154, compared with 0.277 for standard K-means.

Based on the observed results, standard K-means is selected for the final large-scale clustering experiment.

### 5.6 Full-Dataset Clustering

After evaluating clustering performance on progressively larger samples, the K-means model trained on five million tracks is applied to all 39,283,820 unique tracks.

The implementation processes the dataset in batches of 250,000 tracks to reduce memory requirements and avoid loading the entire feature matrix into memory simultaneously.

The resulting cluster assignments are stored in Parquet format. A final verification confirms that every unique track receives a cluster assignment, with no missing assignments or duplicate track identifiers in the resulting data.

The cluster distribution is summarized below.

| Audio group | Number of tracks | Percentage |
|---|---:|---:|
| Energetic audio | 26,217,661 | 66.74% |
| Acoustic and instrumental audio | 9,513,647 | 24.22% |
| Speech-dominant audio | 3,552,512 | 9.04% |
| **Total** | **39,283,820** | **100.00%** |

The full-dataset processing stage is completed in approximately three minutes, including data preparation and batch processing.

The cluster proportions differ by less than 0.01 percentage points between the five-million-track training sample and the full dataset. This indicates that the overall cluster distribution remains relatively stable when the trained model is applied to a substantially larger collection of tracks.

### 5.7 Interpretation of Clustering Results

To understand the characteristics of the resulting clusters, average audio-feature values are calculated for each group.

| Audio feature | Energetic | Acoustic / instrumental | Speech-dominant |
|---|---:|---:|---:|
| Tempo | 124.96 | 107.85 | 112.03 |
| Danceability | 0.61 | 0.42 | 0.67 |
| Energy | 0.68 | 0.23 | 0.33 |
| Loudness | -7.64 | -17.96 | -16.54 |
| Speechiness | 0.10 | 0.06 | 0.89 |
| Acousticness | 0.23 | 0.79 | 0.50 |
| Instrumentalness | 0.14 | 0.53 | 0.00 |
| Valence | 0.55 | 0.26 | 0.46 |

The resulting groups demonstrate several distinct audio patterns:

- **Energetic audio:** The largest cluster contains tracks with relatively high energy, loudness, tempo, and valence. These characteristics suggest that the group contains more energetic and upbeat recordings.
- **Acoustic and instrumental audio:** This cluster contains tracks with higher acousticness and instrumentalness, along with lower energy and loudness. These characteristics suggest quieter and more acoustic or instrumental recordings.
- **Speech-dominant audio:** This cluster contains tracks with substantially higher speechiness and very low instrumentalness. These characteristics suggest the possible presence of spoken-word recordings, podcasts, and other speech-oriented content.

The cluster interpretations are also consistent with several findings from the earlier components of the project. In particular, the relationship between high acousticness, low loudness, and low energy observed during frequent itemset mining is reflected in the characteristics of the acoustic cluster.

However, the cluster labels represent interpretations of numerical audio characteristics rather than verified music genres or content categories.

### 5.8 Summary of Findings

The clustering experiment successfully evaluated three unsupervised learning algorithms using Spotify audio-feature data. The initial evaluation identified three clusters as an appropriate choice based on the silhouette score and the selected feature representation.

The comparison between K-means, hierarchical clustering, and CURE demonstrated that higher internal evaluation scores do not necessarily produce more useful clustering results. Although CURE achieved the highest silhouette score, its highly imbalanced cluster distribution limited its usefulness for identifying broad groups of audio characteristics.

The scalability experiments demonstrated that standard K-means maintained relatively consistent clustering quality as the training sample increased from 100,000 to five million tracks. The trained model was subsequently applied to approximately 39.3 million unique tracks, producing three interpretable audio groups with complete cluster assignment coverage.

These results have several limitations. Silhouette scores near 0.28 indicate that the clusters are not completely separated and that some audio characteristics overlap between groups. The cluster interpretations were not validated using external genre labels, and the computational measurements were obtained from individual runs on a single machine. Furthermore, stable aggregate cluster proportions do not establish independent validation of individual track assignments.

Overall, this experiment demonstrates how clustering techniques can identify meaningful patterns within large-scale audio datasets. The results suggest that K-means provides a practical combination of computational efficiency, scalability, and interpretability for the selected data and research objective.

## 6. Collaborative Filtering (Chapter 9)

The fourth component of the project implements user-based collaborative filtering to generate movie recommendations from user rating data. The objective is to identify users with similar preferences, use their ratings to predict ratings for movies that a target user has not rated, and recommend movies based on predicted ratings.

### 6.1 Dataset Description

The experiment uses the MovieLens rating dataset, which contains:

- 610 users
- 9,724 distinct rated movies
- 100,836 ratings

The data is loaded into a user-to-movie dictionary structure, where each user is associated with the movies they have rated and their corresponding ratings. A separate movie metadata file provides movie titles for displaying recommendations.

This structure allows the implementation to compare users based on movies they have both rated and identify movies that one user has rated but another has not.

### 6.2 User Similarity Using Pearson Correlation

The implementation uses Pearson correlation to measure similarity between users based on commonly rated movies.

For two users, the algorithm first identifies the movies rated by both users. A minimum of five commonly rated movies is required for the full dataset experiment. If the users do not have enough ratings in common, their similarity is assigned a value of zero.

The implementation calculates each user's average rating across all movies they have rated, then uses deviations from these averages for the commonly rated movies to calculate the correlation.

Only users with positive similarity values are considered neighbors. These users are sorted in descending order of similarity so that the most similar users can be selected for prediction and recommendation.

### 6.3 Rating Prediction

Once similar users have been identified, the implementation predicts ratings for movies that the target user has not rated. It considers the top $k$ similar users who have rated the target movie.

Two prediction methods are evaluated.

**1. Similarity-weighted average**

The first method calculates a weighted average of the neighbors' ratings, using their similarity scores as weights:

```math
\hat r_{u,i} =
\frac{\sum_{v \in N_k(u,i)} s(u,v)r_{v,i}}
{\sum_{v \in N_k(u,i)} s(u,v)}
```

Here, $s(u,v)$ represents the similarity between users, and $r_{v,i}$ is the rating given to movie $i$ by neighbor $v$.

**2. Mean-adjusted weighted average**

The second method accounts for differences in users' average rating behavior. Instead of directly averaging neighbors' ratings, it calculates how far each neighbor's rating is above or below that neighbor's average. These weighted deviations are then added to the target user's average rating.

```math
\hat r_{u,i} =
\bar r_u +
\frac{\sum_{v \in N_k(u,i)}
s(u,v)(r_{v,i}-\bar r_v)}
{\sum_{v \in N_k(u,i)}s(u,v)}
```

This approach accounts for users who generally give higher or lower ratings than others.

If no suitable neighbors have rated a movie, the implementation falls back to the target user's average rating.

### 6.4 Experimental Evaluation

The implementation first tests its similarity and prediction functions using a small example containing 10 users and 10 movies. This example demonstrates how Pearson correlation identifies similar users and how missing movie ratings can be predicted.

For the full experiment, the implementation uses the MovieLens dataset. A test set of 500 ratings is created by randomly selecting 500 users and temporarily removing one rating from each selected user. The model predicts the missing ratings, which are then compared with the actual ratings.

Root Mean Squared Error (RMSE) is used to evaluate prediction accuracy:

```math
\text{RMSE} =
\sqrt{\frac{1}{n}\sum_{i=1}^{n}
(\hat r_i-r_i)^2}
```

A lower RMSE indicates that predicted ratings are closer to the actual ratings.

The experiment compares the user-average baseline with both collaborative filtering approaches using different numbers of neighbors.

| Method | Number of neighbors ($k$) | RMSE |
|---|---:|---:|
| User-average baseline | — | 0.976 |
| Similarity-weighted average | 10 | 1.006 |
| Similarity-weighted average | 20 | 0.991 |
| Similarity-weighted average | 50 | 0.990 |
| Mean-adjusted weighted average | 10 | 0.932 |
| Mean-adjusted weighted average | 20 | **0.917** |
| Mean-adjusted weighted average | 50 | 0.920 |

The results show that the plain similarity-weighted average performs worse than the user-average baseline for all three neighbor settings. However, the mean-adjusted method achieves lower RMSE values across all tested neighbor counts.

The best result is obtained with 20 neighbors using the mean-adjusted method, producing an RMSE of 0.917. Compared with the baseline RMSE of 0.976, this represents an improvement of approximately 6.0%.

These results suggest that accounting for differences in users' average rating behavior improves prediction accuracy in this experiment. Increasing the number of neighbors does not necessarily improve performance, as the result with 50 neighbors is slightly worse than the result with 20.

### 6.5 Movie Recommendations

In addition to predicting individual ratings, the implementation generates recommendations for a selected user.

For this experiment, the system generates the top five recommendations for MovieLens user 1 using the 20 most similar users. Candidate movies are collected from those neighbors, excluding movies already rated by the target user. A candidate must have been rated by at least three neighbors to be considered.

The predicted scores are calculated using similarity-weighted averages.

The resulting recommendations are:

| Recommended movie | Predicted rating |
|---|---:|
| Sixth Sense, The (1999) | 4.8 |
| Spider-Man 2 (2004) | 4.7 |
| The Imitation Game (2014) | 4.6 |
| Star Trek: First Contact (1996) | 4.5 |
| Shawshank Redemption, The (1994) | 4.4 |

These recommendations demonstrate how the system uses the preferences of similar users to identify movies that the target user may enjoy.

### 6.6 Summary of Findings

The collaborative filtering experiment implemented a user-based recommendation system using Pearson correlation to measure similarity between users. The system generated predictions using both similarity-weighted averages and a mean-adjusted approach.

The experimental results showed that the mean-adjusted method outperformed both the plain weighted-average method and the user-average baseline. The lowest RMSE of 0.917 was achieved using 20 neighbors, representing an approximately 6.0% improvement over the baseline.

The recommendation experiment also demonstrated how ratings from similar users can be used to identify movies that a target user has not previously rated.

Overall, the results indicate that user-based collaborative filtering can improve rating predictions when differences in individual users' rating behavior are taken into account.
