"""Metrics and figures, used by the `train` and `evaluate` stages."""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from wordcloud import WordCloud


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
    }


def plot_confusion(y_true, y_pred, labels, title) -> Figure:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(matrix, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "#222222"
            ax.text(j, i, matrix[i, j], ha="center", va="center", color=color)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    return fig


def plot_wordclouds(texts, classes, labels, title, max_words, seed) -> Figure:
    """One cloud per class, from the words of the articles assigned to that class."""
    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3.1))
    for ax, label in zip(axes, labels):
        counts = Counter(" ".join(t for t, c in zip(texts, classes) if c == label).split())
        ax.axis("off")
        ax.set_title(label, fontsize=12)
        if counts:  # a weak model may never predict a class
            cloud = WordCloud(width=500, height=420, background_color="white",
                              max_words=max_words, random_state=seed, colormap="viridis")
            ax.imshow(cloud.generate_from_frequencies(counts))
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, file) -> None:
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=130, metadata={"Software": None})
    plt.close(fig)
