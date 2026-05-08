# 🛒 Product Recommendation System

A product recommendation system built using Amazon product ratings data. It analyzes user rating patterns, clusters similar users, and recommends products using collaborative filtering.

## Overview

The project follows a 5-step pipeline:

1. **Load** — Read ~7.8M ratings from `ratings.csv`
2. **Clean** — Filter to active users (≥50 ratings) and popular products (≥5 ratings)
3. **Explore** — Visualize rating distributions with charts and heatmaps
4. **Cluster** — Group similar users using KMeans, Agglomerative, and DBSCAN
5. **Recommend** — Predict top products using cosine similarity collaborative filtering

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (clustering, classification)
- Matplotlib, Seaborn, Plotly
- Streamlit (deployment)

## Project Structure

```
├── ratings.csv                    # Amazon product ratings dataset
├── recommendation_system.ipynb    # Full analysis notebook (5 steps)
├── streamlit_app.py               # Streamlit recommendation app
├── requirements.txt               # Python dependencies
└── charts/                        # Generated visualizations
```

## Getting Started

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`, enter a User ID, and get the top 2 recommended products.

### Run the notebook

Open `recommendation_system.ipynb` in Jupyter to see the full pipeline — data cleaning, EDA, clustering comparison, and the recommendation engine with Decision Tree and Random Forest classifiers (~84% accuracy).

## Dataset

The dataset contains Amazon product ratings with four columns:

| Column | Description |
|--------|-------------|
| userId | Amazon user ID |
| productId | Product ID |
| Rating | Rating (1–5) |
| timestamp | Unix timestamp |

After filtering: ~65K rows, ~1,540 users, ~5,689 products.