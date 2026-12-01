#Plot Task 4 ChemBERTa validation scores and learning curves.
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "figures" / "additional_model"
VARIANTS = [
    ("A_frozen", "A: frozen"),
    ("B_full", "B: full, LR 1e-5"),
    ("C_encoder_lr", "C: full, LR 3e-5"),
]
METRICS = {"regression": "macro_ST-RAE", "classification": "macro_MCC"}


def load_runs() -> dict:
    data = {}
    for task, metric in METRICS.items():
        data[task] = {}
        choose = min if task == "regression" else max
        for name, label in VARIANTS:
            folder = ROOT / "runs" / task / "chemberta" / f"task4_{name}"
            val = json.loads((folder / "validation_metrics.json").read_text(encoding="utf-8"))
            history = [
                json.loads(line)
                for line in (folder / "history.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            best = choose(history, key=lambda r: r[metric])
            data[task][name] = {
                "label": label,
                "score": val[metric],
                "best_epoch": best["epoch"],
                "history": history,
            }
    return data


def make_plots(data: dict) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = ["#0072B2", "#D55E00", "#009E73"]
    outputs: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), constrained_layout=True)
    for ax, (task, metric) in zip(axes, METRICS.items()):
        scores = [data[task][name]["score"] for name, _ in VARIANTS]
        ax.bar(range(len(VARIANTS)), scores, color=colors)
        ax.set_xticks(
            range(len(VARIANTS)),
            [label.replace(": ", ":\n") for _, label in VARIANTS],
            fontsize=8,
        )
        for i, score in enumerate(scores):
            ax.text(i, score + max(scores) * 0.025, f"{score:.4f}", ha="center", fontsize=9)
        ax.set_ylim(0, max(scores) * 1.2)
        ax.set_title(f"{task.title()} ({'lower' if task == 'regression' else 'higher'} is better)")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("ChemBERTa: best validation scores, seed 42")
    for ext in ("png", "pdf"):
        out = FIGURES / f"task4_validation_comparison.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        outputs.append(out)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), sharex="col", constrained_layout=True)
    for col, (task, metric) in enumerate(METRICS.items()):
        for (name, label), color in zip(VARIANTS, colors):
            run = data[task][name]
            epochs = [r["epoch"] for r in run["history"]]
            axes[0, col].plot(epochs, [r["train_loss"] for r in run["history"]], label=label, color=color)
            axes[1, col].plot(epochs, [r[metric] for r in run["history"]], color=color)
            best = run["best_epoch"]
            axes[1, col].scatter([best], [run["history"][best - 1][metric]], color=color, s=24)
        axes[0, col].set_title(task.title())
        axes[0, col].set_ylabel("Training loss")
        axes[1, col].set_ylabel(metric)
        axes[1, col].set_xlabel("Epoch")
        axes[0, col].legend(fontsize=8)
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            ax.set_xticks([1, 5, 10, 15, 20])
    fig.suptitle("ChemBERTa training and validation curves; dots mark selected epochs")
    for ext in ("png", "pdf"):
        out = FIGURES / f"task4_learning_curves.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        outputs.append(out)
    plt.close(fig)

    return outputs


def main() -> None:
    for path in make_plots(load_runs()):
        print(path)


if __name__ == "__main__":
    main()
