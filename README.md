# Student Academic Performance Segmentation

**CodeNova Task 4 — Unsupervised Machine Learning Portfolio Project**

An end-to-end, modular Data Science and Unsupervised Machine Learning project that segments students into actionable academic personas based on their study habits and exam performance.

---

## Project Objective

Educational institutions often struggle to tailor academic support because average metrics hide distinct student behaviors. This project applies unsupervised clustering (**K-Means++**, **Hierarchical Agglomerative Clustering**, and **DBSCAN**) and **Principal Component Analysis (PCA)** to segment 600 students across four core behavioral and academic dimensions:

- `Student_ID` — Unique student identifier (`STU_0001` – `STU_0600`)
- `Study_Hours` — Weekly independent study hours
- `Attendance_Rate` — Class attendance percentage (`%`)
- `Assignments_Submitted` — Number of assignments submitted (out of 20)
- `Exam_Score` — Final exam score (`%`)

---

## Project Structure

```text
Student_Academic_Performance_Segmentation/
│
├── data/
│   ├── raw/
│   │   └── student_performance_raw.csv
│   └── processed/
│       ├── student_performance_cleaned.csv
│       ├── student_performance_scaled.csv
│       └── student_segments.csv
│
├── notebooks/
│   └── student_segmentation.ipynb
│
├── outputs/
│   └── visualizations/
│       ├── 01_feature_distributions.png
│       ├── 02_correlation_heatmap.png
│       ├── 03_elbow_and_silhouette.png
│       ├── 04_pca_clusters.png
│       ├── 05_hierarchical_dendrogram.png
│       ├── 06_cluster_profiles_boxplot.png
│       ├── 07_study_hours_vs_exam_score.png
│       └── 08_cluster_centroid_heatmap.png
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── clustering.py
│   └── visualization.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, SciPy
- **Visualization:** Matplotlib, Seaborn
- **Interactive Analysis:** Jupyter Notebook

---

## Quickstart

1. **Clone or open the project directory:**
   ```bash
   cd Student_Academic_Performance_Segmentation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/student_segmentation.ipynb
   ```
   Or execute it headlessly to regenerate all processed datasets and visualizations:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace notebooks/student_segmentation.ipynb
   ```

---

## Methodology

1. **Synthetic Dataset & Cleaning (`src/data_preprocessing.py`):**
   - Generates a realistic dataset of 600 unique students with minor missing values and duplicate rows to exercise real-world preprocessing.
   - Deduplicates by `Student_ID`, imputes missing numeric values with column medians, enforces domain bounds, and standardizes features with `StandardScaler`.
2. **Optimal Cluster Selection (`src/clustering.py`):**
   - Evaluates `k = 2..10` using **Inertia (Elbow Method)**, **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index**.
3. **Algorithm Comparison:**
   - **K-Means++ (`k=4`):** Silhouette = `0.4852`, Davies-Bouldin = `0.7797`, Calinski-Harabasz = `1158.52`.
   - **Hierarchical Ward (`k=4`):** Silhouette = `0.4819`, Davies-Bouldin = `0.7831`, Calinski-Harabasz = `1145.17`.
   - **DBSCAN (`eps=0.75, min_samples=8`):** Density-based check (merged adjacent dense regions into 1 main cluster with 4 noise points, confirming K-Means/Hierarchical are better suited for partitioning overlapping student cohorts).
4. **Dimensionality Reduction & Visualization (`src/visualization.py`):**
   - 2D PCA captures **93.61%** of total variance (`85.42%` PC1 + `8.19%` PC2).

---

## Key Findings: Student Segments

| Segment | Students | Share | Avg. Study Hours | Avg. Attendance | Avg. Assignments | Avg. Exam Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **High Achievers** | 144 | 24.0% | 25.87 hrs | 92.76% | 18.47 / 20 | 88.78% |
| **Steady Performers** | 206 | 34.3% | 16.40 hrs | 81.70% | 15.05 / 20 | 73.97% |
| **Selective / Crammers** | 129 | 21.5% | 18.09 hrs | 63.18% | 11.21 / 20 | 66.51% |
| **At-Risk Students** | 121 | 20.2% | 6.21 hrs | 56.98% | 7.35 / 20 | 46.68% |

### Actionable Academic Recommendations
- **High Achievers:** Provide honors/research opportunities, peer-mentorship roles, and advanced coursework.
- **Steady Performers:** Offer targeted exam-strategy workshops and structured study-hour nudges to bridge into the top tier.
- **Selective / Crammers:** Introduce attendance check-ins, formative micro-deadlines, and spaced-repetition coaching so study hours translate into stronger exam scores.
- **At-Risk Students:** Trigger early-alert academic advising, mandatory tutoring/office hours, and weekly progress check-ins.
