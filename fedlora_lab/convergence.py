"""Plot observed round-by-round personalization and test-time personalization scores."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .flan.compare import compare, selected_runs

# Fixed styles keep each method recognizable across metrics and datasets.
STYLES = {
    "centralized": ("Centralized LoRA", "#444444", "--", "o"),
    "local": ("Local-LoRA", "#777777", ":", "s"),
    "fedit": ("FedIT", "#0072B2", "-", "o"),
    "ffalora": ("FFA-LoRA", "#B25D08", "-", "s"),
    "flexlora": ("FlexLoRA", "#009E73", "-", "^"),
    "flora": ("FLoRA", "#9D58A1", "-", "D"),
    "feddpa": ("FedDPA-T", "#C93636", "-", "v"),
    "fedlora_qr": ("FedLoRA v2.1 (plain)", "#61451A", "-.", "X"),
    "fedalt": ("FedALT", "#283E83", "-", "P"),
}


def load_history(root):
    # Use the same protocol, paired seeds and baseline roster as comparison.csv.
    compare(root)
    history = defaultdict(lambda: defaultdict(list))
    for config_path, cfg in selected_runs(root):
        dataset, method, seed = cfg["dataset"], cfg["algorithm"], cfg["seed"]
        for number in range(1, cfg["rounds"] + 1):
            path = config_path.parent / f"round-{number:03d}" / "evaluation.json"
            result = json.loads(path.read_text())
            if (result["dataset"], result["algorithm"], result["seed"], result["round"]) != (
                dataset, method, seed, number
            ):
                raise ValueError(f"{path}: mismatched round evaluation")
            for metric in ("P", "TTP"):
                score = result[metric]
                if method == "local" and metric == "TTP":
                    if score is not None:
                        raise ValueError(f"{path}: Local-LoRA protocol evaluates P only")
                    continue
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError(f"{path}: invalid {metric} score {score!r}")
                history[metric, dataset, method][number].append(score)
    return history


def draw_curves(ax, history, metric, dataset):
    from matplotlib.ticker import MaxNLocator

    handles = {}
    for method, (label, color, style, marker) in STYLES.items():
        points = history.get((metric, dataset, method))
        if not points:
            continue
        rounds = sorted(points)
        means = [100 * statistics.mean(points[r]) for r in rounds]
        line, = ax.plot(rounds, means, color=color, linestyle=style, marker=marker,
                        markersize=3.4, linewidth=1.6, label=label)
        handles[label] = line
        if len(points[rounds[0]]) > 1:
            sd = [100 * statistics.stdev(points[r]) for r in rounds]
            ax.fill_between(rounds, [m - s for m, s in zip(means, sd)],
                            [m + s for m, s in zip(means, sd)], color=color, alpha=0.09)
    ax.set_xlabel("Communication round / control checkpoint" if any(
        (metric, dataset, method) in history for method in ("local", "centralized")
    ) else "Communication rounds")
    last = max(rounds)
    ticks = MaxNLocator(integer=True, nbins=6).tick_values(1, last) if last > 1 else []
    ax.set_xticks(sorted({1, last, *(int(t) for t in ticks if 1 < t < last)}))
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)
    return handles


def plot_convergence(root, *, history=None, destination=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if history is None:
        history = load_history(root)
    destination = destination or root
    outputs = []
    for metric, title in (("P", "Personalization"), ("TTP", "Test-time personalization")):
        path = destination / f"convergence_{metric}.png"
        datasets = sorted({dataset for key, dataset, _ in history if key == metric})
        if not datasets:
            path.unlink(missing_ok=True)
            continue
        fig = Figure(figsize=(5.4 * len(datasets) + 1.2, 4.8), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
        handles = {}
        for ax, dataset in zip(axes, datasets, strict=True):
            handles.update(draw_curves(ax, history, metric, dataset))
            ax.set_title(dataset.replace("dataset", "Dataset "))
        axes[0].set_ylabel("ROUGE-1 F1 (0–100)")
        fig.suptitle(f"{title} ({metric})")
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4,
                   frameon=False, fontsize=9)
        fig.savefig(path, dpi=240)
        outputs.append(path)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Output directory containing the formal runs")
    for output in plot_convergence(parser.parse_args().root):
        print(output)
