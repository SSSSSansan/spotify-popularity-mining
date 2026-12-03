# Spotify Track Popularity — Data Mining Final Project

**Team:** Member A, Member B (names to be added)

## Problem
Binary classification: predict whether a Spotify track is popular (`popularity >= 50`) from its audio features and basic metadata.

## Dataset
Spotify Tracks Dataset (114,000 rows, 21 columns): https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

## Setup
    git clone <repo-url> && cd spotify-popularity-mining
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # download dataset.csv from the Kaggle link into data/raw/dataset.csv

## File structure
    data/raw/          original dataset (not committed)
    data/processed/    cleaned data and train/val/test splits
    notebooks/         analysis notebooks (see run order)
    src/               shared code: config, metrics, genre map, features
    results/           metrics and figures
    models/            trained models (not committed)
    report/            project report
    slides/            presentation

## Run order
01 preprocessing -> 02 EDA -> 03 feature engineering -> 04a models (baseline, LogReg, KNN) -> 04b models (Decision Tree, Random Forest, XGBoost) -> 05 evaluation -> 06 results -> 07 robustness

## Team contribution
See CONTRIBUTIONS.md
