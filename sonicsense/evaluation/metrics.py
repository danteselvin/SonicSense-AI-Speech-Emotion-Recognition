"""Scoring and confusion-matrix export in a stable class order."""

from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def collect_metrics(expected, predicted, classes: tuple[str, ...]) -> dict:
    report = classification_report(
        expected, predicted, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "samples": len(expected),
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "classification_report": report,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=classes).tolist(),
    }


def export_report(output: Path, name: str, metrics: dict, classes: tuple[str, ...]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    matrix = np.asarray(metrics["confusion_matrix"])
    figure = Figure(figsize=(8.6, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Clips", shrink=0.85)
    axis.set(
        xticks=range(len(classes)), yticks=range(len(classes)),
        xticklabels=classes, yticklabels=classes,
        xlabel="Predicted expression", ylabel="Labeled expression",
        title=f"RAVDESS held-out speakers · {name.replace('_', ' ').title()}",
    )
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, str(value), ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "black")
    figure.savefig(output / f"{name}_confusion_matrix.png", dpi=180)

    lines = ["Class           Precision     Recall         F1    Support"]
    for label in (*classes, "macro avg", "weighted avg"):
        row = metrics["classification_report"][label]
        lines.append(
            f"{label:14} {row['precision']:10.4f} {row['recall']:10.4f} "
            f"{row['f1-score']:10.4f} {int(row['support']):10}"
        )
    lines.append(f"Accuracy: {metrics['accuracy']:.4f}")
    (output / f"{name}_classification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
