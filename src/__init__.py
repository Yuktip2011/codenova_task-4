"""Student Academic Performance Segmentation package."""

from .data_preprocessing import (
    FEATURE_COLUMNS,
    generate_synthetic_student_data,
    load_raw_data,
    preprocess_data,
    save_processed_data,
)
from .clustering import (
    evaluate_k_range,
    fit_kmeans,
    fit_hierarchical,
    fit_dbscan,
    compute_pca_projection,
    profile_clusters,
    assign_segment_labels,
)
from .visualization import (
    plot_feature_distributions,
    plot_correlation_heatmap,
    plot_elbow_and_silhouette,
    plot_pca_clusters,
    plot_dendrogram,
    plot_cluster_boxplots,
    plot_study_vs_exam,
    plot_cluster_centroid_heatmap,
)

__all__ = [
    "FEATURE_COLUMNS",
    "generate_synthetic_student_data",
    "load_raw_data",
    "preprocess_data",
    "save_processed_data",
    "evaluate_k_range",
    "fit_kmeans",
    "fit_hierarchical",
    "fit_dbscan",
    "compute_pca_projection",
    "profile_clusters",
    "assign_segment_labels",
    "plot_feature_distributions",
    "plot_correlation_heatmap",
    "plot_elbow_and_silhouette",
    "plot_pca_clusters",
    "plot_dendrogram",
    "plot_cluster_boxplots",
    "plot_study_vs_exam",
    "plot_cluster_centroid_heatmap",
]
