# visualizer.py — Plots for domain comparison: histograms, box plots, PCA, t-SNE
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from config import PLOTS_DIR, PALETTE, FIGURE_DPI, DISEASE_NAMES


def _save(fig, name: str, disease: str):
    out = os.path.join(PLOTS_DIR, disease)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.png")
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_histograms(ham_df: pd.DataFrame, pad_df: pd.DataFrame,
                             disease: str, features: list[str]):
    n = len(features)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.5), facecolor="#0f1117")
    fig.suptitle(f"{DISEASE_NAMES.get(disease, disease)} — Feature Distributions",
                 color="#e0e0e0", fontsize=13, y=1.01)
    for i, feat in enumerate(features):
        ax = axes.flat[i]
        ax.set_facecolor("#1a1d27")
        if feat in ham_df.columns:
            ax.hist(ham_df[feat].dropna(), bins=30, alpha=0.7,
                    color=PALETTE["HAM10000"], label="HAM10000", density=True)
        if feat in pad_df.columns:
            ax.hist(pad_df[feat].dropna(), bins=30, alpha=0.7,
                    color=PALETTE["PAD-UFES"], label="PAD-UFES-20", density=True)
        ax.set_title(feat, color="#8b8fa8", fontsize=8)
        ax.tick_params(colors="#6b7280", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2e3142")
        ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="#e0e0e0")
    for j in range(i + 1, rows * cols):
        axes.flat[j].set_visible(False)
    return _save(fig, "feature_histograms", disease)


def plot_boxplots(ham_df: pd.DataFrame, pad_df: pd.DataFrame,
                  disease: str, features: list[str]):
    data, labels, colours = [], [], []
    for feat in features:
        if feat not in ham_df.columns:
            continue
        data.append(ham_df[feat].dropna().values)
        labels.append(f"{feat}\nHAM")
        colours.append(PALETTE["HAM10000"])
        data.append(pad_df[feat].dropna().values)
        labels.append(f"{feat}\nPAD")
        colours.append(PALETTE["PAD-UFES"])

    fig, ax = plt.subplots(figsize=(max(12, len(features) * 2.5), 5), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")
    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, col in zip(bp["boxes"], colours):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7, color="#8b8fa8")
    ax.tick_params(colors="#6b7280")
    for sp in ax.spines.values():
        sp.set_edgecolor("#2e3142")
    ax.set_title(f"{DISEASE_NAMES.get(disease, disease)} — Box Plots", color="#e0e0e0")
    return _save(fig, "boxplots", disease)


def plot_pca(ham_df: pd.DataFrame, pad_df: pd.DataFrame, disease: str):
    numeric_cols = [c for c in ham_df.columns if c in pad_df.columns
                    and ham_df[c].dtype in [np.float64, np.float32, float]]
    ham_clean = ham_df[numeric_cols].dropna()
    pad_clean = pad_df[numeric_cols].dropna()
    X = pd.concat([ham_clean, pad_clean], ignore_index=True)
    y = (["HAM10000"] * len(ham_clean)) + (["PAD-UFES"] * len(pad_clean))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")
    for label, col in PALETTE.items():
        if label not in ["HAM10000", "PAD-UFES"]:
            continue
        mask = [l == label for l in y]
        ax.scatter(coords[mask, 0], coords[mask, 1], c=col, label=label, alpha=0.6, s=20)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", color="#6b7280")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", color="#6b7280")
    ax.set_title(f"{DISEASE_NAMES.get(disease, disease)} — PCA", color="#e0e0e0")
    ax.legend(facecolor="#1a1d27", labelcolor="#e0e0e0")
    ax.tick_params(colors="#6b7280")
    for sp in ax.spines.values():
        sp.set_edgecolor("#2e3142")
    return _save(fig, "pca", disease)


def plot_tsne(ham_df: pd.DataFrame, pad_df: pd.DataFrame, disease: str):
    numeric_cols = [c for c in ham_df.columns if c in pad_df.columns
                    and ham_df[c].dtype in [np.float64, np.float32, float]]
    ham_clean = ham_df[numeric_cols].dropna()
    pad_clean = pad_df[numeric_cols].dropna()
    X = pd.concat([ham_clean, pad_clean], ignore_index=True)
    y = (["HAM10000"] * len(ham_clean)) + (["PAD-UFES"] * len(pad_clean))
    X_scaled = StandardScaler().fit_transform(X)
    perp = min(30, len(X_scaled) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
    coords = tsne.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")
    for label, col in PALETTE.items():
        if label not in ["HAM10000", "PAD-UFES"]:
            continue
        mask = [l == label for l in y]
        ax.scatter(coords[mask, 0], coords[mask, 1], c=col, label=label, alpha=0.6, s=20)
    ax.set_title(f"{DISEASE_NAMES.get(disease, disease)} — t-SNE", color="#e0e0e0")
    ax.legend(facecolor="#1a1d27", labelcolor="#e0e0e0")
    ax.tick_params(colors="#6b7280")
    for sp in ax.spines.values():
        sp.set_edgecolor("#2e3142")
    return _save(fig, "tsne", disease)


def plot_transformation_comparison(orig_df: pd.DataFrame, trans_df: pd.DataFrame,
                                    pad_df: pd.DataFrame, disease: str, features: list[str]):
    n = min(len(features), 6)
    feats = features[:n]
    fig, axes = plt.subplots(1, n, figsize=(n * 4, 4), facecolor="#0f1117")
    if n == 1:
        axes = [axes]
    fig.suptitle(f"{DISEASE_NAMES.get(disease, disease)} — Before vs After Transformation",
                 color="#e0e0e0", fontsize=11)
    for ax, feat in zip(axes, feats):
        ax.set_facecolor("#1a1d27")
        for df, label, col in [(orig_df, "HAM (orig)", PALETTE["HAM10000"]),
                                (trans_df, "HAM (transformed)", PALETTE["Transformed"]),
                                (pad_df, "PAD-UFES-20", PALETTE["PAD-UFES"])]:
            if feat in df.columns:
                ax.hist(df[feat].dropna(), bins=20, alpha=0.6, color=col,
                        label=label, density=True)
        ax.set_title(feat, color="#8b8fa8", fontsize=8)
        ax.tick_params(colors="#6b7280", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2e3142")
        ax.legend(fontsize=6, facecolor="#1a1d27", labelcolor="#e0e0e0")
    return _save(fig, "transformation_comparison", disease)
