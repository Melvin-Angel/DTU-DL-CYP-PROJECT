"""Plot the final test comparison, marking missing artifacts explicitly."""

from ast import literal_eval
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "figures" / "final_comparison"
METRICS = {"regression": "ST-RAE", "classification": "MCC"}
RUNS = {
    "Morgan MLP": {
        "regression": "morgan_mlp/morgan_regression_weight_decay_3e2",
        "classification": "morgan_mlp/morgan_classification_weight_decay_1e3_batch128",
    },
    "Atom-JEPA": {
        "regression": "atom_jepa/2026-11-18_19-26-16",
        "classification": "atom_jepa/2026-11-18_21-44-26",
    },
    "ChemBERTa": {
        "regression": "chemberta/task4_C_encoder_lr",
        "classification": "chemberta/task4_A_frozen",
    },
}


def read_test_score(model: str, task: str, folder: str) -> float | None:
    run = ROOT / "runs" / task / folder
    metrics_file = run / "test_metrics.json"
    if metrics_file.is_file():
        scores = json.loads(metrics_file.read_text(encoding="utf-8"))
        return scores["macro_" + METRICS[task]]
    if model == "Morgan MLP":
        job = {"regression": 29873127, "classification": 29873129}[task]
        log = ROOT / f"outputs/task2/cyp_{job}.out"
        prefix = "Held-out test metrics: "
        if log.is_file():
            results = [
                line.removeprefix(prefix)
                for line in log.read_text(encoding="utf-8").splitlines()
                if line.startswith(prefix)
            ]
            if len(results) == 1:
                return literal_eval(results[0])["macro_" + METRICS[task]]
    return None


def main() -> None:
    rows = {
        model: {task: read_test_score(model, task, folder) for task, folder in tasks.items()}
        for model, tasks in RUNS.items()
    }
    colors = ("#667085", "#16766f", "#8b4d99")
    panels = (
        ("regression", "Inhibition regression", "MA-ST-RAE (lower is better)"),
        ("classification", "TDI classification", "Mean MCC (higher is better)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.1), layout="constrained")
    for ax, (task, title, label) in zip(axes, panels, strict=True):
        for index, ((model, scores), color) in enumerate(zip(rows.items(), colors, strict=True)):
            score = scores[task]
            if score is None:
                ax.annotate("Pending import", (0, index), xytext=(5, 0),
                            textcoords="offset points", va="center", color="#555555")
            else:
                ax.barh(index, score, height=0.55, color=color)
                offset = 5 if score >= 0 else -5
                ax.annotate(f"{score:.4f}", (score, index), xytext=(offset, 0),
                            textcoords="offset points", va="center",
                            ha="left" if score >= 0 else "right")
        ax.set_yticks(range(len(rows)), list(rows))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        valid_scores = [values[task] for values in rows.values() if values[task] is not None]
        ax.set_xlim(min([0.0, *valid_scores]) * 1.35, max([0.1, *valid_scores]) * 1.35)
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = OUTPUT_DIR / f"task5_test_comparison.{extension}"
        fig.savefig(path, dpi=180)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
