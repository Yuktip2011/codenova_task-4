"""Publication-quality visualization helpers for student segmentation analysis."""

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

SEGMENT_ORDER = [
    "High Achievers",
    "Steady Performers",
    "Selective / Crammers",
    "At-Risk Students",
]

SEGMENT_PALETTE = {
    "High Achievers": "#1b9e77",
    "Steady Performers": "#386cb0",
    "Selective / Crammers": "#f0a202",
    "At-Risk Students": "#d95f02",
}


def _save_fig(fig: plt.Figure, save_path: Optional[Path | str]) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")


def _resolve_segment_order_and_palette(segments: pd.Series):
    """Return ordered segment labels and matching color palette for any k."""
    unique_segs = list(pd.unique(segments))
    ordered = [s for s in SEGMENT_ORDER if s in unique_segs]
    if len(ordered) == len(unique_segs) and ordered:
        return ordered, {s: SEGMENT_PALETTE[s] for s in ordered}
    fallback_order = sorted(str(s) for s in unique_segs)
    colors = sns.color_palette("Set2", n_colors=len(fallback_order))
    return fallback_order, dict(zip(fallback_order, colors))


def plot_feature_distributions(
    df: pd.DataFrame,
    features: List[str],
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot histograms with KDE curves for each numeric feature."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ["#2b5c8f", "#1b9e77", "#7570b3", "#d95f02"]

    for ax, col, color in zip(axes.flat, features, colors):
        sns.histplot(df[col], kde=True, ax=ax, color=color, bins=24, alpha=0.75)
        mean_val = df[col].mean()
        ax.axvline(mean_val, color="#222222", linestyle="--", linewidth=1.3, label=f"Mean: {mean_val:.1f}")
        ax.set_title(col.replace("_", " "), fontweight="bold")
        ax.set_xlabel(col.replace("_", " "))
        ax.legend(frameon=True)

    fig.suptitle("Distribution of Student Study Habits & Exam Scores", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, save_path)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    features: List[str],
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot Pearson correlation matrix heatmap."""
    corr = df[features].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_elbow_and_silhouette(
    k_metrics_df: pd.DataFrame,
    optimal_k: int = 4,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot Elbow (WCSS) and Silhouette Score curves for K selection."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(k_metrics_df["k"], k_metrics_df["Inertia"], marker="o", linewidth=2.2, color="#2b5c8f")
    ax1.axvline(optimal_k, color="#d95f02", linestyle="--", linewidth=1.5, label=f"Selected k = {optimal_k}")
    ax1.set_title("Elbow Method (Within-Cluster Sum of Squares)", fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.set_xticks(k_metrics_df["k"])
    ax1.legend()

    ax2.plot(k_metrics_df["k"], k_metrics_df["Silhouette_Score"], marker="s", linewidth=2.2, color="#1b9e77")
    ax2.axvline(optimal_k, color="#d95f02", linestyle="--", linewidth=1.5, label=f"Selected k = {optimal_k}")
    ax2.set_title("Silhouette Score by Number of Clusters", fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(k_metrics_df["k"])
    ax2.legend()

    fig.suptitle("Optimal Cluster Count Diagnostics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, save_path)
    return fig


def plot_pca_clusters(
    pca_df: pd.DataFrame,
    segments: pd.Series,
    explained_variance: np.ndarray,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot 2D PCA projection colored by student segment with centroids."""
    plot_df = pca_df.copy()
    plot_df["Segment"] = segments.values

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    order, palette = _resolve_segment_order_and_palette(plot_df["Segment"])

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Segment",
        hue_order=order,
        palette=palette,
        s=60,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )

    centroids = plot_df.groupby("Segment")[["PC1", "PC2"]].mean()
    ax.scatter(
        centroids["PC1"],
        centroids["PC2"],
        marker="X",
        s=220,
        c="#111111",
        edgecolor="white",
        linewidth=1.5,
        label="Cluster Centroids",
        zorder=5,
    )

    ax.set_title("Student Segments in 2D PCA Space", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(f"Principal Component 1 ({explained_variance[0] * 100:.1f}% Variance)")
    ax.set_ylabel(f"Principal Component 2 ({explained_variance[1] * 100:.1f}% Variance)")
    ax.legend(title="Student Segment", frameon=True, loc="best")
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot truncated Ward hierarchical clustering dendrogram."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=45.0,
        leaf_font_size=9.5,
        show_contracted=True,
        ax=ax,
    )
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Cluster Size (or Sample Index)")
    ax.set_ylabel("Euclidean Distance")
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_cluster_boxplots(
    df: pd.DataFrame,
    features: List[str],
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot boxplots comparing each feature across student segments."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    order, palette = _resolve_segment_order_and_palette(df["Segment"])

    for ax, col in zip(axes.flat, features):
        sns.boxplot(
            data=df,
            x="Segment",
            y=col,
            hue="Segment",
            order=order,
            hue_order=order,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{col.replace('_', ' ')} by Segment", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col.replace("_", " "))
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Academic & Study Habit Profiles Across Segments", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, save_path)
    return fig


def plot_study_vs_exam(
    df: pd.DataFrame,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot Study Hours vs Exam Score colored by segment and sized by Attendance."""
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    order, palette = _resolve_segment_order_and_palette(df["Segment"])

    sns.scatterplot(
        data=df,
        x="Study_Hours",
        y="Exam_Score",
        hue="Segment",
        hue_order=order,
        palette=palette,
        size="Attendance_Rate",
        sizes=(30, 160),
        alpha=0.80,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )
    ax.set_title("Study Hours vs. Exam Score by Student Segment", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Weekly Study Hours")
    ax.set_ylabel("Exam Score (%)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_cluster_centroid_heatmap(
    df: pd.DataFrame,
    scaled_df: pd.DataFrame,
    features: List[str],
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot standardized (Z-score) mean feature heatmap for each student segment."""
    temp = scaled_df[features].copy()
    temp["Segment"] = df["Segment"].values
    order, _ = _resolve_segment_order_and_palette(temp["Segment"])
    centroid_z = temp.groupby("Segment")[features].mean().loc[order]
    centroid_z.columns = [c.replace("_", " ") for c in centroid_z.columns]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.heatmap(
        centroid_z,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.8,
        cbar_kws={"label": "Standardized Z-Score"},
        ax=ax,
    )
    ax.set_title("Segment Signature Heatmap (Standardized Feature Means)", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("")
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig
