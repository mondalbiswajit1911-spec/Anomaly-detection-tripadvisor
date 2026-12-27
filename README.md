# Anomaly Detection on TripAdvisor Dataset

Unsupervised anomaly detection on user rating patterns across four attraction categories
(Museum, Park, Restaurant, Nightlife) using **Isolation Forest** and **DBSCAN**.

## Project Structure

```
.
├── Anomaly_Detection_Tripadvisor.ipynb   # Full pipeline notebook
├── tripadvisor_reviews.csv               # Input dataset (980 users)
├── anomaly_results.csv                   # Output with anomaly flags
├── eda_hist.png                          # EDA histograms
├── iso_pca.png                           # Isolation Forest PCA plot
├── dbscan_pca.png                        # DBSCAN PCA plot
└── README.md
```

## Dataset

- 980 users, 4 features: `avg_museum_rating`, `avg_park_rating`, `avg_restaurant_rating`, `avg_nightlife_rating`
- No missing values.

## Methodology

1. **EDA** — distributions and statistics.
2. **Preprocessing** — StandardScaler normalization.
3. **Isolation Forest** — contamination=0.05 → 49 anomalies.
4. **DBSCAN** — eps=1.5, min_samples=5 → 16 noise points (3 clusters).
5. **Comparison & visualization** via PCA (2D).

## Results

| Method | Anomalies |
|---|---|
| Isolation Forest | 49 |
| DBSCAN (noise) | 16 |
| Flagged by both | 15 |

## Visualizations

![EDA](eda_hist.png)
![Isolation Forest](iso_pca.png)
![DBSCAN](dbscan_pca.png)

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Anomaly_Detection_Tripadvisor.ipynb
```

## Notes

- Isolation Forest detects global outliers; DBSCAN flags low-density noise.
- Overlap (15 users) increases confidence in flagged anomalies.
- Results saved to `anomaly_results.csv`.