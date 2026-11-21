"""Sequential Flower simulation with separate private state for every visual client."""

import csv
import json
import time

import numpy as np
import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.supercore.task_identity import TaskIdentity

from ..local_grid import LocalGrid, context
from .aggregation import decompose, stack, weighted_mean


def select(state, suffix):
    return {k: v for k, v in state.items() if k.endswith(suffix)}


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Simulation:
    def __init__(self, cfg, task, method, output):
        self.cfg, self.task, self.data = cfg, task, task.data
        self.method, self.output = method, output
        self.start = task.fresh(cfg.seed)
        self.head = task.initial_head
        self.active = self.start
        self.offset = {}
        self.flex_full = {}
        self.last_stack = {}
        self.worker_offset = {}
        self.worker_version = 0
        self.client = ClientApp()
        self.client.train()(self.work)
        self.client.evaluate()(self.work)
        self.grid = LocalGrid({}, self.client, cfg.clients)
        self.round = 0
        self.history = []
        self.up = self.down = 0

    def work(self, msg, context):
        i, stage = context.node_config["id"], msg.content["cfg"]["stage"]
        training = msg.metadata.message_type == "train"
        method, cfg, task = self.method, self.cfg, self.task
        seed = cfg.seed + self.round * 10000 + i

        def read(key):
            return msg.content[key].to_torch_state_dict() if key in msg.content else {}

        fresh = self.start
        if method == "flora":
            fresh = task.fresh(cfg.seed + self.round * 10000)
        active = {**fresh, **read("active")}
        head = {**task.initial_head, **read("head")}
        # In this single-machine runner the synchronized FLoRA base is stored once.
        # Every participating client has consumed the same sequence of stacked updates.
        offset = {}
        if "offset" in msg.content:
            offset = read(
                "offset"
            )  # A newly joined client needs the whole base update.
        elif "stack" in msg.content:
            version = msg.content["cfg"]["version"]
            if version != self.worker_version:
                if version != self.worker_version + 1:
                    raise RuntimeError("Missing FLoRA broadcast")
                update = read("stack")
                for name in task.layers:
                    self.worker_offset[name] = (
                        self.worker_offset.get(name, 0)
                        + update[name + ".b"] @ update[name + ".a"]
                    )
                self.worker_version = version
            offset = self.worker_offset
        task.configure(
            active,
            head,
            offset=offset,
            freeze_a=method == "ffalora",
            full_update=read("full_update"),
        )
        outgoing, out_head, metrics = {}, {}, {}
        if training:
            adapters, out_head = task.fit(i, cfg.epochs, seed)
            outgoing = select(adapters, ".b") if method == "ffalora" else adapters
        else:
            metrics["before"] = task.accuracy(i, "test")
            if stage == "seen":
                metrics["validation"] = task.accuracy(i, "val")
            else:
                task.fit(i, cfg.adapt_epochs, seed)
                metrics["after"] = task.accuracy(i, "test")
        reply = RecordDict({"cfg": MetricRecord(metrics)})
        if outgoing:
            reply["active"] = ArrayRecord(outgoing)
        if out_head:
            reply["head"] = ArrayRecord(out_head)
        return Message(reply, reply_to=msg)

    def call(self, i, stage, active, head, training=True, full_update=None):
        version = self.round - 1 if training else self.round
        rec = RecordDict({"cfg": ConfigRecord({"stage": stage, "version": version})})
        payload = {
            "active": active,
            "head": head,
            "full_update": full_update,
        }
        if self.method == "flora":
            if stage == "adapt":
                payload["offset"] = self.offset
            else:
                payload["stack"] = self.last_stack
        for k, state in payload.items():
            if state:
                rec[k] = ArrayRecord(state)
        msg = Message(
            rec, dst_node_id=i + 1, message_type="train" if training else "evaluate"
        )
        (reply,) = self.grid.send_and_receive([msg])
        # Count serialized arrays on training messages, excluding evaluation.
        if training:
            self.down += sum(v.count_bytes() for v in rec.array_records.values())
            self.up += sum(
                v.count_bytes() for v in reply.content.array_records.values()
            )
        return (
            {
                k: v.to_torch_state_dict()
                for k, v in reply.content.array_records.items()
            },
            dict(reply.content["cfg"]),
        )

    def weights(self, ids):
        sizes = [len(self.data.partitions[i]["train"]) for i in ids]
        return [n / sum(sizes) for n in sizes]

    def record(self, stage):
        self.history.append(
            {
                "round": self.round,
                "stage": stage,
                "cumulative_up_bytes": self.up,
                "cumulative_down_bytes": self.down,
            }
        )
        print(f"{self.method}: round {self.round} ({stage})", flush=True)

    def flat_payload(self):
        if self.method == "flora":
            return {}
        if self.method == "ffalora":
            return select(self.active, ".b")
        return self.active

    def flat(self):
        ids = self.data.seen
        weights = self.weights(ids)
        for step in range(1, self.cfg.rounds + 1):
            self.round = step
            arrays = [
                self.call(
                    i,
                    "train",
                    self.flat_payload(),
                    head=self.head,
                )[0]
                for i in ids
            ]
            self.head = weighted_mean([a["head"] for a in arrays], weights)
            states = [a["active"] for a in arrays]
            if self.method in ("flora", "flexlora"):
                stacked = stack(states, weights)
                if self.method == "flexlora":
                    self.active = decompose(stacked, self.cfg.rank)
                    self.flex_full = stacked
                else:
                    self.last_stack = stacked
                    for name in self.task.layers:
                        delta = stacked[name + ".b"] @ stacked[name + ".a"]
                        self.offset[name] = self.offset.get(name, 0) + delta
            else:
                self.active = {**self.start, **weighted_mean(states, weights)}
            self.record("train")

    def centralized(self):
        self.task.configure(self.start, self.head)
        optimizer = self.task.optimizer()
        for step in range(1, self.cfg.rounds + 1):
            self.round = step
            self.active, self.head = self.task.fit(
                None, self.cfg.epochs, self.cfg.seed + step * 10000, optimizer
            )
            self.record("centralized")

    def evaluate(self):
        rows = []
        central = self.method == "centralized"
        cohorts = (("pooled", range(self.cfg.clients)),) if central else (
            ("seen", self.data.seen), ("unseen", self.data.unseen)
        )
        for split, ids in cohorts:
            for i in ids:
                if central:
                    metrics = {
                        "before": self.task.accuracy(i, "test"),
                        "validation": self.task.accuracy(i, "val"),
                    }
                else:
                    # Score the full FlexLoRA product on seen clients; new clients
                    # start adaptation from the dispatched rank-r approximation.
                    full = self.method == "flexlora" and split == "seen"
                    _, metrics = self.call(
                        i, "seen" if split == "seen" else "adapt",
                        {} if full else self.flat_payload(), self.head,
                        training=False, full_update=self.flex_full if full else None,
                    )
                rows.append(
                    {
                        "client": i,
                        "split": split,
                        "domain": self.data.domains[i],
                        "n_test": len(self.data.partitions[i]["test"]),
                        "validation": metrics.get("validation"),
                        "before": metrics["before"],
                        "after": metrics.get("after"),
                    }
                )
        save_csv(self.output / "clients.csv", rows)
        seen = [r["before"] for r in rows if r["split"] == "seen"]
        unseen = [r for r in rows if r["split"] == "unseen"]
        summary = {
            "all_test_accuracy": np.average(
                [r["before"] for r in rows], weights=[r["n_test"] for r in rows]
            ),
            "training_examples": sum(
                len(self.data.partitions[i]["train"])
                for i in (range(self.cfg.clients) if central else self.data.seen)
            ),
            "seen_mean": np.mean(seen) if seen else None,
            "seen_p10": np.percentile(seen, 10) if seen else None,
            "unseen_before": np.mean([r["before"] for r in unseen]) if unseen else None,
            "unseen_after": np.mean([r["after"] for r in unseen]) if unseen else None,
            "training_upload_bytes": self.up,
            "training_download_bytes": self.down,
        }
        if self.cfg.dataset == "domainnet":
            domain_rows = []
            for domain in sorted(set(self.data.domains)):
                part = [
                    r["before"]
                    for r in rows
                    if r["split"] in ("seen", "pooled") and r["domain"] == domain
                ]
                if part:
                    domain_rows.append(
                        {
                            "domain": domain,
                            "clients": len(part),
                            ("pooled_mean" if central else "seen_mean"): np.mean(part),
                        }
                    )
            save_csv(self.output / "domains.csv", domain_rows)
        return summary

    def execute(self, grid, context):
        self.grid = grid
        self.output.mkdir()
        started = time.perf_counter()
        if self.cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if self.method == "centralized":
            self.centralized()
        else:
            self.flat()
        save_csv(self.output / "rounds.csv", self.history)
        summary = self.evaluate()
        summary["wall_seconds"] = time.perf_counter() - started
        summary["cuda_peak_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if self.cfg.device == "cuda" else 0
        )
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(self.method, summary, flush=True)
        if self.cfg.save:
            torch.save(
                {
                    "active": self.active,
                    "head": self.head,
                    "offset": self.offset,
                    "flex_full": self.flex_full,
                },
                self.output / "adapters.pt",
            )


def run(cfg, task, methods, folder):
    TaskIdentity.run_id, TaskIdentity.node_id, TaskIdentity.task_id = 1, 0, 1
    summaries = []
    for method in methods:
        simulation = Simulation(cfg, task, method, folder / method)
        app = ServerApp()

        app.main()(simulation.execute)
        app(simulation.grid, context(0, {}))
        summaries.append(
            {
                "method": method,
                **json.loads((simulation.output / "summary.json").read_text()),
            }
        )
        save_csv(folder / "comparison.csv", summaries)
