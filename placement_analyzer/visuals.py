"""Matplotlib visualisations (dashboard, radar chart, confusion matrix)."""
import io

import matplotlib
matplotlib.use("Agg")  # headless backend - works in Flask & servers
import matplotlib.pyplot as plt
import numpy as np

from .config import CATEGORY_COLORS, CATEGORY_ORDER, LABELS

PURPLE, GREEN, BLUE, RED = "#8B5CF6", "#10B981", "#3B82F6", "#EF4444"


def dashboard(analyzer):
    """2x3 dashboard of the whole batch."""
    df, m = analyzer.data, analyzer.metrics
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("AI Placement Readiness Analyzer - Dashboard", fontsize=16, fontweight="bold")

    ax[0, 0].hist(df["readiness_score"], bins=20, color=PURPLE, edgecolor="black")
    ax[0, 0].set(title="Readiness Score Distribution", xlabel="Readiness score", ylabel="Students")

    counts = df["readiness_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0)
    ax[0, 1].bar(counts.index, counts.values, color=[CATEGORY_COLORS[c] for c in counts.index])
    ax[0, 1].set(title="Readiness Categories", ylabel="Students")
    for i, v in enumerate(counts.values):
        ax[0, 1].text(i, v + 1, int(v), ha="center")

    top = list(m["feature_importance"].items())[:8][::-1]
    ax[0, 2].barh([LABELS.get(k, k.title()) for k, _ in top], [v for _, v in top], color=GREEN)
    ax[0, 2].set(title="Top Features for Placement Prediction", xlabel="Importance")

    rng = np.random.default_rng(0)
    ax[1, 0].scatter(df["readiness_score"], df["placed"] + rng.uniform(-0.06, 0.06, len(df)),
                     alpha=0.6, color=PURPLE)
    ax[1, 0].set(title="Placement vs Readiness Score", xlabel="Readiness score")
    ax[1, 0].set_yticks([0, 1], ["Not placed", "Placed"])

    ax[1, 1].scatter(df["cgpa"], df["readiness_score"], c=df["placed"], cmap="coolwarm_r", alpha=0.7)
    ax[1, 1].set(title="CGPA vs Readiness (blue = placed)", xlabel="CGPA", ylabel="Readiness score")

    _draw_confusion(ax[1, 2], m["confusion_matrix"])
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def _draw_confusion(ax, cm):
    ax.imshow(cm, cmap="Purples")
    ax.set(title="Confusion Matrix (test set)", xlabel="Predicted", ylabel="Actual",
           xticks=[0, 1], yticks=[0, 1], xticklabels=["Not placed", "Placed"],
           yticklabels=["Not placed", "Placed"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")


def confusion_matrix_fig(analyzer):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    _draw_confusion(ax, analyzer.metrics["confusion_matrix"])
    fig.tight_layout()
    return fig


def student_radar(analysis):
    """Radar chart: student vs batch average vs placed students."""
    rows = analysis["comparison"]["dimensions"]
    labels = [r["label"] for r in rows]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    for key, name, color, style in [("student", f"{analysis['student_id']}", PURPLE, "-"),
                                    ("placed_avg", "Placed students avg", GREEN, "--"),
                                    ("batch_avg", "Batch avg", "#9CA3AF", ":")]:
        vals = [r[key] for r in rows] + [rows[0][key]]
        ax.plot(angles, vals, style, color=color, linewidth=2, label=name)
        if key == "student":
            ax.fill(angles, vals, color=color, alpha=0.2)
    ax.set_xticks(angles[:-1], labels, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title("Skill Profile vs Benchmarks", pad=20, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.12), fontsize=8)
    fig.tight_layout()
    return fig


def student_gap_bars(analysis):
    rows = analysis["comparison"]["dimensions"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r["student"] for r in rows], 0.4, color=PURPLE, label=analysis["student_id"])
    ax.barh(y + 0.2, [r["placed_avg"] for r in rows], 0.4, color=GREEN, label="Placed avg")
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="% of maximum", title="Skill Gap Analysis")
    ax.legend()
    fig.tight_layout()
    return fig


def to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
