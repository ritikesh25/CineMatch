# CineMatch 🎬

A collaborative filtering movie recommendation system built with Python, `scikit-surprise`, `scikit-learn`, and `Hyperopt`. It explores user rating distributions, compares multiple collaborative filtering algorithms using RMSE, MAE, and Hit Rate, optimizes hyperparameters, and exports a nearest-neighbors model for inference.

**Author:** [ritikesh25](https://github.com/ritikesh25)

## Features

- **Exploratory Data Analysis & Cleaning**: Rating distribution analysis, popularity ranking, and IQR-based outlier filtering.
- **Model Comparison (`Surprise`)**: Benchmarks `SVD`, `NMF`, `SVDpp`, `KNNBasic`, and `KNNBaseline` (both user-based and item-based collaborative filtering) using 5-fold cross-validation (`RMSE`, `MAE`).
- **Top-N & Hit Rate Evaluation**: Leave-One-Out cross-validation with `GetTopN` and `HitRate` metrics to measure top-N recommendation relevance.
- **Hyperparameter Tuning**: Bayesian optimization of `KNNBasic` similarity options and neighborhood size (`k`) using `Hyperopt`.
- **Model Export**: Fits a sparse `NearestNeighbors` model (`scikit-learn`) and exports `.pkl` artifacts (`model.pkl`, `movie_names.pkl`, `data.pkl`, `movie_pivot.pkl`) for downstream serving.

## Project Structure

```text
CineMatch/
├── data/
│   ├── movies.csv                              # Movie IDs, titles, and genres
│   └── normal data.csv                         # User-movie rating interactions
├── notebooks/
│   └── Recommender_System-Modelisation.ipynb   # EDA, modeling, evaluation & export
├── requirements.txt                            # Python dependencies
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ritikesh25/CineMatch.git
cd CineMatch
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open `notebooks/Recommender_System-Modelisation.ipynb` in Jupyter Notebook / JupyterLab or VS Code and run the cells sequentially.

## Tech Stack

- **Data Processing**: `pandas`, `numpy`, `scipy`
- **Visualization**: `matplotlib`
- **Recommendation & ML**: `surprise`, `scikit-learn`, `hyperopt`
