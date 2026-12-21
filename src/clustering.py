"""Unsupervised clustering models, evaluation metrics, and cluster profiling."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_k_range(
    scaled_df: pd.DataFrame,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate K-Means clustering quality across a range of cluster counts.

    Computes Inertia (WCSS), Silhouette Score, Davies-Bouldin Index, and
    Calinski-Harabasz Index for each candidate k.
    """
    records = []
    X = scaled_df.values

    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = model.fit_predict(X)
        records.append(
            {
                "k": k,
                "Inertia": float(model.inertia_),
                "Silhouette_Score": float(silhouette_score(X, labels)),
                "Davies_Bouldin_Index": float(davies_bouldin_score(X, labels)),
                "Calinski_Harabasz_Index": float(calinski_harabasz_score(X, labels)),
            }
        )

    return pd.DataFrame(records)


def fit_kmeans(
    scaled_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray, Dict[str, float]]:
    """Fit K-Means++ clustering and return model, labels, and validation metrics."""
    X = scaled_df.values
    model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    labels = model.fit_predict(X)

    metrics = {
        "n_clusters": n_clusters,
        "inertia": float(model.inertia_),
        "silhouette_score": float(silhouette_score(X, labels)),
        "davies_bouldin_index": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz_index": float(calinski_harabasz_score(X, labels)),
    }
    return model, labels, metrics


def fit_hierarchical(
    scaled_df: pd.DataFrame,
    n_clusters: int = 4,
    linkage_method: str = "ward",
) -> Tuple[AgglomerativeClustering, np.ndarray, np.ndarray, Dict[str, float]]:
    """Fit Agglomerative Hierarchical clustering and compute linkage matrix."""
    X = scaled_df.values
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    labels = model.fit_predict(X)
    linkage_matrix = linkage(X, method=linkage_method)

    metrics = {
        "n_clusters": n_clusters,
        "silhouette_score": float(silhouette_score(X, labels)),
        "davies_bouldin_index": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz_index": float(calinski_harabasz_score(X, labels)),
    }
    return model, labels, linkage_matrix, metrics


def fit_dbscan(
    scaled_df: pd.DataFrame,
    eps: float = 0.75,
    min_samples: int = 8,
) -> Tuple[DBSCAN, np.ndarray, Dict[str, float | int]]:
    """Fit DBSCAN density-based clustering for comparative evaluation."""
    X = scaled_df.values
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    unique_clusters = [c for c in set(labels) if c != -1]
    n_noise = int((labels == -1).sum())

    if len(unique_clusters) >= 2:
        non_noise_mask = labels != -1
        sil = float(silhouette_score(X[non_noise_mask], labels[non_noise_mask]))
    else:
        sil = float("nan")

    metrics = {
        "n_clusters_found": len(unique_clusters),
        "noise_points": n_noise,
        "silhouette_score_non_noise": sil,
    }
    return model, labels, metrics


def compute_pca_projection(
    scaled_df: pd.DataFrame,
    n_components: int = 2,
    random_state: int = 42,
) -> Tuple[PCA, pd.DataFrame, np.ndarray]:
    """Project scaled features onto principal components for 2D visualization."""
    pca = PCA(n_components=n_components, random_state=random_state)
    coords = pca.fit_transform(scaled_df.values)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    pca_df = pd.DataFrame(coords, columns=cols, index=scaled_df.index)
    return pca, pca_df, pca.explained_variance_ratio_


def assign_segment_labels(
    df: pd.DataFrame,
    cluster_col: str = "Cluster",
) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """Map numeric cluster IDs to meaningful academic persona names.

    Clusters are ordered by mean Exam_Score and Attendance_Rate so labels remain
    consistent across runs.
    """
    summary = df.groupby(cluster_col)[
        ["Study_Hours", "Attendance_Rate", "Assignments_Submitted", "Exam_Score"]
    ].mean()

    # Rank clusters: highest exam score -> High Achievers, lowest -> At-Risk Students
    ordered_ids = summary.sort_values("Exam_Score", ascending=False).index.tolist()

    if len(ordered_ids) == 4:
        # Distinguish middle two clusters by Attendance_Rate
        mid_two = ordered_ids[1:3]
        mid_two_sorted = sorted(
            mid_two, key=lambda cid: summary.loc[cid, "Attendance_Rate"], reverse=True
        )
        ordered_ids = [ordered_ids[0], mid_two_sorted[0], mid_two_sorted[1], ordered_ids[3]]
        persona_names = [
            "High Achievers",
            "Steady Performers",
            "Selective / Crammers",
            "At-Risk Students",
        ]
    else:
        persona_names = [f"Segment {i + 1}" for i in range(len(ordered_ids))]

    mapping = dict(zip(ordered_ids, persona_names))
    out_df = df.copy()
    out_df["Segment"] = out_df[cluster_col].map(mapping)
    return out_df, mapping


def profile_clusters(
    df: pd.DataFrame,
    group_col: str = "Segment",
) -> pd.DataFrame:
    """Create a comprehensive statistical profile table for each student segment."""
    feature_cols = ["Study_Hours", "Attendance_Rate", "Assignments_Submitted", "Exam_Score"]
    profile = df.groupby(group_col)[feature_cols].agg(["mean", "std"]).round(2)
    profile.columns = [f"{col}_{stat}" for col, stat in profile.columns]

    counts = df[group_col].value_counts()
    profile.insert(0, "Student_Count", counts)
    profile.insert(1, "Share_Pct", (counts / len(df) * 100).round(1))

    return profile.sort_values("Exam_Score_mean", ascending=False)
