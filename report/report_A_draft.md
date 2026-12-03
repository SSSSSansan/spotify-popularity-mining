# Report draft, Member A sections (all numbers come from notebooks 01, 03, 04a)

## 1. Problem definition

**Problem.** Streaming platforms host tens of millions of tracks, and only a small share gets a large audience. We ask whether the popularity of a Spotify track can be predicted from its audio characteristics and basic metadata. We frame it as binary classification: a track is *popular* if its Spotify popularity score (0-100) is at least 50.

**Why it matters.** A reliable popularity signal helps labels and artists to prioritise promotion, helps platforms to rank new releases, and shows how much of a track's success is explained by its sound alone versus factors outside the audio (artist fame, marketing, release timing).

**Objectives.** (1) Build a clean, leakage-free pipeline from raw data to model-ready features. (2) Compare a baseline and five models (Logistic Regression, KNN, Decision Tree, Random Forest, XGBoost) with metrics suited to imbalanced data. (3) Identify which features matter and where the models fail.

**Research questions.**
- RQ1: Can audio features and basic metadata predict whether a track is popular better than a naive baseline?
- RQ2: Does mean popularity differ significantly across genre families, and does genre add predictive power beyond audio features?
- RQ3: Which features matter most for popularity?
- RQ4: Do the engineered features improve model performance?

**Why this dataset.** The Spotify Tracks Dataset is open, has 21 columns and 114,000 rows (89,740 unique tracks after cleaning), which exceeds the course minimum of 40,000 records and 15 features. It mixes numeric, binary and categorical variables, has a real-world noisy target and contains duplicate and invalid values, so every preprocessing step has to be justified.

## 2. Dataset description

- **Source:** Kaggle, "Spotify Tracks Dataset" (maharshipandya), https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
- **Size:** 114,000 rows and 21 columns in the raw file (one column is a junk index). 114 genres.
- **Target:** `popularity` (integer 0-100; mean 33.24, std 22.31, median 35, 75th percentile 50). We use `is_popular = 1` if `popularity >= 50`.
- **Feature types:** numeric audio features (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`) and `duration_ms`; binary `explicit`, `mode`; categorical `key`, `time_signature`, `track_genre`; identifiers and text (`track_id`, `artists`, `album_name`, `track_name`).
- **Missing values:** one row has missing `artists`, `album_name` and `track_name`. No other column has NaN. Invalid zeros: `tempo` 157 rows, `time_signature` 163 rows (raw file), and one `duration_ms == 0` row (the same row that has missing text).
- **Duplicates:** no fully duplicated rows, but the same track is listed once per genre: 24,259 extra rows with a repeated `track_id`, leaving 89,741 unique `track_id` values in the raw file (89,740 after dropping the row with missing text).
- **Class distribution (after deduplication, 89,740 tracks):** 68,531 not popular (76.37%) and 21,209 popular (23.63%), imbalance ratio about 3.2 : 1. Tracks with `popularity == 0` make up 14.05% of raw rows and 10.53% of unique tracks.
- **Split:** stratified 70/15/15: train 62,818 (23.63% positive), validation 13,461 (23.64%), test 13,461 (23.63%).

## 3. Preprocessing (decisions and justification)

| Step | Decision | Justification |
|---|---|---|
| Junk index, text NaN | Dropped `Unnamed: 0`; dropped 1 row with missing text | The index carries no information; text is not a feature, so the loss is negligible. |
| Duplicates | One row per `track_id` (113,999 -> 89,740 rows), first occurrence kept; added `n_genres` and `genre_family` (most frequent family, ties alphabetical) | The same track under several genres would appear in train and test (leakage) and be counted twice. 720 tracks have different `popularity` values between duplicate rows (largest spread 44 points), but only 10 of them lie on both sides of the threshold of 50, so the label noise is small. |
| Genre | 114 genres mapped to 11 families, none fell into `other` | 114 categories are too sparse for one-hot encoding; families give large groups and need no target encoding. |
| Invalid values | `tempo == 0` (157 tracks) and `time_signature == 0` (162 tracks) set to NaN, imputed with the train median inside the pipeline | Zeros are "not detected", not real measurements; train-only imputation avoids leakage. No track has `key == -1` and the only zero `duration_ms` was in the removed row, so those rules did not affect any data. |
| Outliers | No rows deleted; IQR table and boxplots; `log1p` on `duration_ms`, `speechiness`, `instrumentalness`, `liveness` and `RobustScaler` for LogReg and KNN; raw values for trees | Outlier shares are large for some features (instrumentalness 21.9%, speechiness 11.9%, liveness 7.8%, loudness 5.6%, duration 4.7%) and reflect real tracks. Skewness supports the log choice (duration 11.1, speechiness 4.5, liveness 2.1, instrumentalness 1.6). |
| Target | `popularity >= 50`; popularity-0 tracks kept | 50 is the 75th percentile, giving an interpretable "top quarter" and mild imbalance; zero-popularity tracks are real tracks. |
| Encoding and scaling | `explicit`, `mode` as 0/1; `key`, `time_signature`, `genre_family` one-hot; `RobustScaler` for linear/distance models | Low-cardinality categoricals without ordinal meaning; robust scaling is not driven by outliers. |
| Split | Stratified 70/15/15, once, `random_state=42`, files saved to disk; no `track_id` is shared between splits | Same split for all models; EDA and fitting use train only; test untouched until notebook 05. |

## 5. Feature engineering

**Engineered features.** `n_genres` (number of genres of a track), `n_artists` (artists on the track), `energy_acoustic_diff = energy - acousticness`, `vibe_score = (valence + danceability + energy) / 3`. All are label-free, so they cannot leak the target.

**Selection (train only).** No feature is near-constant (the largest dominant-value share is 91.4%, for `explicit`). Two pairs exceed |r| = 0.85: `energy_acoustic_diff` with `acousticness` (r = -0.95) and with `energy` (r = 0.91); `energy_acoustic_diff` has the lower mutual information and is removed, which leaves 18 features. Mutual information ranks `duration_ms`, `n_genres`, `tempo` and `genre_family` highest and `mode`, `time_signature`, `key` lowest; the Random Forest importance ranking agrees moderately (Spearman 0.70), with `genre_family`, `n_genres`, `duration_ms` and `instrumentalness` on top.

**PCA.** On the 9 standardised audio features, the first component explains 32.0% of the variance and 8 of 9 components are needed to reach 95% (cumulative 94.8% at 7, 98.5% at 8). A LogReg with the audio block replaced by PCA components gives the same cross-validated PR-AUC as the original features (0.3808 vs 0.3808), so PCA brings no compression or gain and is not used in the final models.

**Do engineered features help (RQ4, cross-validation on train)?** LogReg PR-AUC: 0.3764 without engineered features, 0.3808 with all four. `n_genres` alone gives 0.3801; `energy_acoustic_diff` and `vibe_score` add exactly nothing for LogReg because they are linear combinations of features it already has. Random Forest (3-fold CV, 150 trees): 0.4551 without, 0.4820 with the four features. Caveat: `n_genres` is partly a property of how the dataset was sampled (popular tracks appear in more genre lists), so its gain should be reported with that caveat.

## 6a. Baseline, Logistic Regression and KNN (validation set)

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC (val) | PR-AUC (train) |
|---|---|---|---|---|---|---|---|
| Baseline (stratified dummy) | 0.50 | 0.249 | 0.244 | 0.247 | 0.508 | 0.240 | 0.237 |
| Logistic Regression (C = 10, balanced) | 0.49 | 0.338 | 0.683 | 0.452 | 0.681 | 0.388 | 0.382 |
| KNN (k = 51, distance weights) | 0.24 | 0.422 | 0.704 | 0.528 | 0.769 | 0.497 | 1.000 |

- Both models beat the baseline (PR-AUC 0.388 and 0.497 against 0.240, which equals the positive share), so audio features and metadata carry real but moderate signal (RQ1, partial).
- LogReg shows no overfitting (train-validation PR-AUC gap -0.007). KNN's train score is 1.000 because with distance weights every point is its own nearest neighbour; the honest number is the validation score.
- KNN is clearly better than LogReg on validation (0.497 vs 0.388), which points to non-linear structure. A likely part of this is that similar-sounding tracks of the same artist or album, which have similar popularity, end up in both train and validation; the artist-grouped robustness check (notebook 07) should measure this before KNN's advantage is trusted.
- Tuning: LogReg PR-AUC is almost flat in `C` (0.3792 for C = 0.01 up to 0.3809 for C = 10). For KNN, distance weighting is better than uniform at every k, and k = 31, 51 and 101 are within 0.002.
- Class imbalance: class weights, SMOTE (train folds only) and no balancing give practically the same PR-AUC for LogReg (validation 0.388, 0.391, 0.392) and the same F1 at the tuned threshold (0.452, 0.450, 0.452). Imbalance is mild, so the simple class-weight choice is sufficient.
