"""Flower App shared by the local CPU runner and the Flower simulation runtime."""
import csv
import json
import math
import tempfile
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp

from ..aggregation import METHODS, LayerState
from .task import backbone, evaluate, projections, train, train_blocks

client = ClientApp()
server = ServerApp()


@client.train()
def train_client(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)
    cfg = msg.content["config"]
    merged = {}
    if cfg["method"] == "flora" and cfg["round"] > 1:
        merged = context.state["merged"].to_torch_state_dict()
    updates, n, loss = train(cfg, msg.content["arrays"].to_torch_state_dict(), merged)
    if cfg["method"] == "flora":
        context.state["merged"] = ArrayRecord(merged)
    records = RecordDict({"arrays": ArrayRecord(updates),
                          "metrics": MetricRecord({"client": cfg["client"], "examples": n, "loss": loss})})
    return Message(records, reply_to=msg)


def run_method(cfg, nodes, grid, output):
    method, root = cfg["method"], cfg["root"]
    layers = {name: LayerState(layer.weight.shape, cfg["seed"] + i, torch.zeros_like(layer.weight))
              for i, (name, layer) in enumerate(projections(backbone(root)).items())}
    if not layers:
        raise ValueError("No query/value projections found in the backbone")
    ranks = ([cfg["low-rank"], cfg["high-rank"]] if method in ("flexlora", "flora")
             else [cfg["rank"]] * 2)
    if any(not 1 <= r <= min(layer.shape) for r in ranks for layer in layers.values()):
        raise ValueError(f"Invalid client ranks: {ranks}")

    central = method == "centralized"
    training_examples = None
    if central:
        ranks = [cfg["rank"]]
        blocks = train_blocks({**cfg, "round": 1, "client": None}, {}, {}, cfg["rounds"])
    history = []
    for step in range(cfg["rounds"] + 1):
        loss, upload, download = None, 0, 0
        if step and central:
            factors, training_examples, loss = next(blocks)
            for name, state in layers.items():
                state.delta = factors[name + ".b"] @ factors[name + ".a"]
        elif step:
            requests = []
            for index, (node, rank) in enumerate(zip(nodes, ranks, strict=True)):
                payload = {f"{name}.{k}": v.contiguous() for name, state in layers.items()
                           for k, v in state.dispatch(method, rank).items()}
                arrays = ArrayRecord(payload)
                download += arrays.count_bytes()
                records = RecordDict({"arrays": arrays, "config": ConfigRecord(
                    {**cfg, "round": step, "client": index, "rank": rank})})
                requests.append(Message(records, dst_node_id=node, message_type="train", group_id=str(step)))
            replies = list(grid.send_and_receive(requests))
            for msg in replies:
                if msg.has_error():
                    raise RuntimeError(str(msg.error))
            replies.sort(key=lambda m: m.content["metrics"]["client"])
            if [m.content["metrics"]["client"] for m in replies] != list(range(len(nodes))):
                raise RuntimeError("Round incomplete: expected exactly one reply per client")
            metrics = [m.content["metrics"] for m in replies]
            total = sum(m["examples"] for m in metrics)
            training_examples = total
            weights = [m["examples"] / total for m in metrics]
            loss = sum(w * m["loss"] for w, m in zip(weights, metrics, strict=True))
            upload = sum(m.content["arrays"].count_bytes() for m in replies)
            updates = [m.content["arrays"].to_torch_state_dict() for m in replies]
            for name, state in layers.items():
                keys = ["b"] if method == "ffalora" else ["a", "b"]
                state.aggregate(method, [{k: u[f"{name}.{k}"] for k in keys} for u in updates], weights)

        delta = {name: state.delta for name, state in layers.items()}
        scores = evaluate(root, delta, cfg["batch"])
        if not all(math.isfinite(x) for x in [*scores.values(), *([] if loss is None else [loss])]):
            raise FloatingPointError(f"Nonfinite result: {method}, round {step}")
        row = {"round": step, "train_loss": loss, **scores, "upload_bytes": upload,
               "download_bytes": download}
        history.append(row)
        print(f"{method:8} round {step}  loss={scores['test_loss']:.4f}  "
              f"accuracy={scores['test_accuracy']:.2%}", flush=True)
    path = output / method
    path.mkdir()
    with (path / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    torch.save(delta, path / "delta.pt")
    (path / "config.json").write_text(json.dumps({**cfg, "client_ranks": [] if central else ranks,
        "training_examples": training_examples,
        "assets": json.loads((Path(root) / "assets/manifest.json").read_text())}, indent=2))


@server.main()
def main(grid: Grid, context: Context) -> None:
    torch.set_num_threads(1)
    cfg = dict(context.run_config)
    root = Path(cfg["root"]).resolve()
    cfg["root"] = str(root)
    if not (root / "assets/manifest.json").is_file():
        raise ValueError("Set root to the absolute project directory containing prepared assets/")
    methods = METHODS if cfg["method"] == "all" else (cfg["method"],)
    if any(m not in METHODS for m in methods):
        raise ValueError(f"Choose one of {METHODS} or all")
    if min(cfg["rounds"], cfg["epochs"], cfg["batch"]) < 1 or not 0 < cfg["lr"] < float("inf"):
        raise ValueError("rounds, epochs, batch and lr must be positive")
    nodes = []
    if any(method != "centralized" for method in methods):
        deadline = time.monotonic() + 30
        nodes = sorted(grid.get_node_ids())
        while len(nodes) < 2 and time.monotonic() < deadline:
            time.sleep(0.25)
            nodes = sorted(grid.get_node_ids())
        if len(nodes) != 2:
            raise ValueError(f"Configure exactly two simulated clients, got {len(nodes)}")
    base = root / "results"
    base.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    print(f"Results: {output}", flush=True)
    for method in methods:
        run_method({**cfg, "method": method}, nodes, grid, output)
