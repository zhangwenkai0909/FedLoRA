"""Export the final client-level tables and convergence figures for a formal training task."""

import argparse
import csv
import json
import math
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from .convergence import STYLES, draw_curves, load_history, plot_convergence
from .flan.compare import compare, selected_runs
from .flan.data import TASKS
from .flan.protocol import execution_history

HEADINGS = {
    "dataset1": ("Paraphrase", "Entailment", "Structure\nto text", "Text\nformatting",
                 "Linguistic\nacceptability", "Word sense", "Coreference", "Question\nclass."),
    "dataset2": ("Paraphrase", "Sentence\ncompletion", "Question\nentailment", "Word\nsegmentation",
                 "Headline\ngeneration", "Boolean QA", "Sentiment", "Science QA"),
}
SECTIONS = {"P": "Personalization", "TTP": "Test-Time Personalization"}


def client_scores(result, dataset):
    tasks = TASKS[dataset]
    n = len(tasks)
    if result["algorithm"] == "local":
        records = sorted(result["clients"], key=lambda row: row["client_id"])
        if [(r["model_client"], r["client_id"], r["task_name"]) for r in records] != [
            (i, i, name) for i, name in enumerate(tasks)
        ] or result["TTP"] is not None:
            raise ValueError("Incomplete or inconsistent local evaluation")
        scores = {"P": [r["rouge1"] for r in records]}
    else:
        matrix = result["cross_client_matrix"]
        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError(f"Expected a {n} by {n} client/task matrix")
        for row in matrix:
            if not all(type(v) in (float, int) and 0 <= v <= 1 for v in row):
                raise ValueError("Invalid ROUGE-1 value in client/task matrix")
        scores = {"P": [matrix[i][i] for i in range(n)], "TTP": list(map(statistics.mean, matrix))}
    for metric, values in scores.items():
        if not all(type(v) in (float, int) and 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid client scores for {metric}")
        if not math.isclose(statistics.mean(values), result[metric], abs_tol=1e-10):
            raise ValueError(f"Client scores disagree with recorded {metric}")
    return scores


def task_tables(root, summaries):
    samples = defaultdict(list)
    for path, cfg in selected_runs(root):
        final = path.parent / f"round-{cfg['rounds']:03d}" / "evaluation.json"
        scores = client_scores(json.loads(final.read_text()), cfg["dataset"])
        for metric, values in scores.items():
            samples[cfg["dataset"], metric, cfg["algorithm"]].append(values)

    tables = defaultdict(list)
    for summary in summaries:
        dataset, method = summary["dataset"], summary["method"]
        for metric in SECTIONS:
            if summary[metric] is None:
                continue
            vectors = samples[dataset, metric, method]
            values = [100 * statistics.mean(col) for col in zip(*vectors, strict=True)]
            average = 100 * summary[metric]
            if not math.isclose(statistics.mean(values), average, abs_tol=1e-8):
                raise ValueError(f"{dataset}/{method}: {metric} differs from comparison table")
            tables[dataset].append((metric, method, [*values, average]))
    return tables


def draw_table(path, dataset, rows):
    from matplotlib.figure import Figure

    sections = [metric for metric in SECTIONS if any(r[0] == metric for r in rows)]
    height = 2.3 + len(rows) + len(sections)
    fig = Figure(figsize=(14, 0.36 * height + 0.35))
    ax = fig.add_axes([0.012, 0.035, 0.976, 0.94])
    ax.set(xlim=(0, 11.3), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, text, **kwargs):
        ax.text(x, y, text, va="center", family="DejaVu Serif", **kwargs)

    columns = [2.8 + i for i in range(9)]
    ax.hlines(0.08, 0, 11.3, lw=1.8, color="black")
    title = dataset.replace("dataset", "Federated Dataset ")
    label(6.8, 0.55, f"{title}   ·   ROUGE-1 F1 (0–100)", ha="center", weight="bold", size=13)
    label(0.12, 1.55, "Methods", size=12)
    for x, heading in zip(columns, (*HEADINGS[dataset], "Average"), strict=True):
        label(x, 1.55, heading, ha="center", size=10)
    y = 2.3
    for metric in sections:
        ax.axhspan(y, y + 1, color="#ebedef", zorder=0)
        ax.hlines(y, 0, 11.3, lw=0.6, color="black")
        label(0.12, y + 0.5, SECTIONS[metric], style="italic", size=12)
        selected = [(method, values) for key, method, values in rows if key == metric]
        best = [max(round(v, 2) for v in col) for col in zip(*(v for _, v in selected))]
        y += 1
        top = y
        for method, values in selected:
            label(0.12, y + 0.5, STYLES[method][0], size=11)
            for x, value, winning in zip(columns, values, best, strict=True):
                label(x, y + 0.5, f"{value:.2f}", ha="center", size=11,
                      weight="bold" if round(value, 2) == winning else "normal")
            y += 1
        ax.vlines([2.27, 10.28], top, y, lw=0.6, color="#777777")
    ax.hlines(y - 0.025, 0, 11.3, lw=1.8, color="black")
    fig.savefig(path, dpi=220)


def paired_figure(path, dataset, history):
    from matplotlib.figure import Figure

    metrics = [m for m in SECTIONS if any(key[:2] == (m, dataset) for key in history)]
    fig = Figure(figsize=(5.6 * len(metrics) + 0.6, 4.6), layout="constrained")
    axes = fig.subplots(1, len(metrics), squeeze=False)[0]
    handles = {}
    for panel, ax, metric in zip(("a", "b"), axes, metrics):
        handles.update(draw_curves(ax, history, metric, dataset))
        name = "Personalization" if metric == "P" else "TTP"
        ax.set_title(f"({panel}) {name} ({dataset.replace('dataset', 'Dataset ')})")
        ax.set_ylabel("ROUGE-1 F1 (0–100)")
    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncols=min(4, len(handles)), frameon=False, fontsize=9)
    fig.savefig(path, dpi=240)


def export(root):
    summaries = compare(root)
    tables = task_tables(root, summaries)
    history = load_history(root)
    # Render the full report before replacing any existing output.
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch)
        executions = {p.parent.name: execution_history(p.parent, cfg) for p, cfg in selected_runs(root)}
        (stage / "execution_manifest.json").write_text(json.dumps(executions, indent=2))
        with (stage / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
        plot_convergence(root, history=history, destination=stage)
        for dataset, rows in tables.items():
            with (stage / f"table_{dataset}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["metric", "method", *TASKS[dataset], "Average"])
                for metric in SECTIONS:
                    for key, method, values in rows:
                        if key == metric:
                            writer.writerow([metric, method, *(f"{v:.2f}" for v in values)])
            draw_table(stage / f"table_{dataset}.png", dataset, rows)
            paired_figure(stage / f"convergence_{dataset}.png", dataset, history)
        outputs = [root / item.name for item in sorted(stage.iterdir())]
        for output in outputs:
            (stage / output.name).replace(output)
        for dataset in TASKS.keys() - tables.keys():
            for filename in (f"table_{dataset}.csv", f"table_{dataset}.png", f"convergence_{dataset}.png"):
                (root / filename).unlink(missing_ok=True)
        if (root / "convergence_TTP.png") not in outputs:
            (root / "convergence_TTP.png").unlink(missing_ok=True)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for output in export(parser.parse_args().root):
        print(output)
