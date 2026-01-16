# Gamescape

A machine learning project that predicts Steam game sentiment using review data and game metadata.

## What this does

This project takes Steam game reviews and tries to predict whether a game will have positive or negative reception based on its metadata alone - things like genre, price, categories, and tags. The idea is to predict sentiment without actually looking at the review text, which could be useful for new game releases that don't have reviews yet.

## The data

- Steam reviews dataset (~24k games after filtering)
- Game metadata including genres, categories, steamspy tags, price, age rating
- Target variable is the positive review rate (fraction of positive reviews per game)

## Notebooks

**Pre-processing.ipynb**

Handles all the data wrangling:
- Loads raw review data from GCS
- Filters to English reviews only
- Aggregates reviews to game level (one row per game)
- Calculates metrics like positive rate, review count, average playtime
- Encodes categorical features (genres, categories, tags) using multi-hot encoding
- Joins with game metadata
- Outputs a clean ML-ready dataset

**ML_Pipeline.ipynb**

Trains and evaluates three models:
- Linear Regression (baseline)
- Gradient Boosted Trees
- Random Forest

Each model predicts the positive review rate using metadata features only. Includes evaluation metrics (RMSE, MAE, R²) and visualization plots.

## Results

The models achieve modest predictive power. Random Forest and GBT perform better than linear regression, but R² values are relatively low (~0.08-0.15). This makes sense - game sentiment depends heavily on factors not captured in metadata like gameplay quality, bugs, community management, etc.

## Tech stack

- PySpark for data processing (ran on Dataproc)
- Google Cloud Storage for data
- Spark MLlib for modeling
- Matplotlib/Seaborn for plots

## Running it yourself

You'll need:
- A Spark environment (local or cluster)
- Access to the data files (or your own Steam data)
- Python with pyspark, matplotlib, seaborn, pandas

The notebooks are set up to read from GCS paths, so you'd need to update those to point to your own data location.
