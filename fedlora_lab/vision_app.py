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

from .hierarchy import (
    cluster,
    decompose,
    distance,
    relative_change,
    stack,
    subspace,
    update_ema,
    weighted_mean,
)
from .local_grid import LocalGrid, context

VISION_METHODS = (
    "local",
    "fedit",
    "flexlora",
    "ffalora",
    "flora",
    "fedsa",
    "fedalt",
    "hilora",
)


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
        self.groups = {}
        self.branches = {}
        self.ema = {}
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

        private = (
            context.state["private"].to_torch_state_dict()
            if "private" in context.state
            else {}
        )
        fresh = self.start
        if method == "flora":
            fresh = task.fresh(cfg.seed + self.round * 10000)
        active = {**fresh, **read("active"), **private}
        head = {**task.initial_head, **read("head")}
        if method == "local":
            head.update({k: v for k, v in private.items() if k.startswith("head.")})
        parents = [read(k) for k in ("root", "branch") if k in msg.content]
        if method == "fedalt":
            # The server broadcasts the mean of individual factors. A seen client
            # subtracts its own last contribution to obtain the other clients' mean.
            mean = read("active")
            if private:
                count = len(self.data.seen)
                parents = [
                    {k: (count * v - private[k]) / (count - 1) for k, v in mean.items()}
                ]
            else:
                parents = [mean]
            active = {**fresh, **private}
        if stage in ("probe", "adapt") and method == "hilora":
            active = fresh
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
            parents,
            offset,
            freeze_a=method == "ffalora",
            freeze_head=method == "hilora" and stage != "root",
            mix=method == "fedalt",
        )
        outgoing, out_head, metrics = {}, {}, {}
        if stage in ("seen", "adapt"):
            metrics["before"] = task.accuracy(i, "test")
            if stage == "seen":
                metrics["validation"] = task.accuracy(i, "val")
        if training or stage == "adapt":
            epochs = cfg.adapt_epochs if stage == "adapt" else cfg.epochs
            adapters, updated_head = task.fit(
                i,
                epochs,
                seed,
                penalty=0.5 * cfg.lr
                if method == "hilora" and parents and stage != "probe"
                else 0,
                steps=cfg.probe_steps if stage == "probe" else 0,
            )
            if stage == "probe":
                outgoing = select(adapters, ".b")
            elif stage == "adapt":
                metrics["after"] = task.accuracy(i, "test")
            elif stage == "leaf" or method == "local":
                if stage == "leaf":
                    metrics["change"] = relative_change(active, adapters)
                personal = adapters if stage == "leaf" else {**adapters, **updated_head}
                context.state["private"] = ArrayRecord(personal)
            elif method == "fedalt":
                routers = {
                    n + ".router": p.router.detach().cpu().clone()
                    for n, p in task.layers.items()
                }
                context.state["private"] = ArrayRecord({**adapters, **routers})
                outgoing, out_head = adapters, updated_head
            elif method == "fedsa":
                context.state["private"] = ArrayRecord(select(adapters, ".b"))
                outgoing, out_head = select(adapters, ".a"), updated_head
            else:
                outgoing = select(adapters, ".b") if method == "ffalora" else adapters
                if stage != "cluster":
                    out_head = updated_head
        reply = RecordDict({"cfg": MetricRecord(metrics)})
        if outgoing:
            reply["active"] = ArrayRecord(outgoing)
        if out_head:
            reply["head"] = ArrayRecord(out_head)
        return Message(reply, reply_to=msg)

    def call(self, i, stage, active, parents=(), head=None, training=True):
        version = self.round - 1 if training else self.round
        rec = RecordDict({"cfg": ConfigRecord({"stage": stage, "version": version})})
        payload = {
            "active": active,
            "head": head,
            **dict(zip(("root", "branch"), parents)),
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
        # Count serialized arrays on training messages, excluding evaluation and routing probes.
        if training and stage != "probe":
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
        if self.method in ("local", "flora"):
            return {}
        if self.method == "ffalora":
            return select(self.active, ".b")
        if self.method == "fedsa":
            return select(self.active, ".a")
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
                    head=self.head if self.method != "local" else None,
                )[0]
                for i in ids
            ]
            if self.method != "local":
                self.head = weighted_mean([a["head"] for a in arrays], weights)
                states = [a["active"] for a in arrays]
                if self.method in ("flora", "flexlora"):
                    stacked = stack(states, weights)
                    if self.method == "flexlora":
                        self.active = decompose(stacked, self.cfg.rank, False)
                        self.flex_full = stacked
                    else:
                        self.last_stack = stacked
                        for name in self.task.layers:
                            delta = stacked[name + ".b"] @ stacked[name + ".a"]
                            self.offset[name] = self.offset.get(name, 0) + delta
                else:
                    adapter_weights = (
                        [1 / len(ids)] * len(ids)
                        if self.method == "fedalt"
                        else weights
                    )
                    self.active = {
                        **self.start,
                        **weighted_mean(states, adapter_weights),
                    }
            self.record("train")

    def shared_tier(self, ids, limit, stage, parents):
        weights = self.weights(ids)
        state = self.start
        used = 0
        for j in range(limit):
            self.round += 1
            replies = [self.call(i, stage, state, parents, self.head)[0] for i in ids]
            updates = [r["active"] for r in replies]
            if stage == "root":
                self.head = weighted_mean([r["head"] for r in replies], weights)
                for i, s in zip(ids, updates, strict=True):
                    self.ema[i] = update_ema(self.ema.get(i, {}), s)
            new = decompose(stack(updates, weights), self.cfg.rank, True)
            converged = relative_change(state, new) <= self.cfg.tolerance
            state = new
            self.record(stage)
            used = j + 1
            if converged:
                break
        return state, used

    def hierarchy(self):
        cfg = self.cfg
        root_rounds, cluster_rounds, leaf_rounds = cfg.tiers
        self.active, _ = self.shared_tier(self.data.seen, root_rounds, "root", ())
        self.groups = cluster(self.ema, cfg.kmin, cfg.kmax, cfg.seed)
        root_end = self.round
        largest = 0
        for g in sorted(set(self.groups.values())):
            ids = [i for i in self.data.seen if self.groups[i] == g]
            self.round = root_end
            self.branches[g], used = self.shared_tier(
                ids, cluster_rounds, "cluster", [self.active]
            )
            largest = max(largest, used)
        self.round = root_end + largest
        remaining = list(self.data.seen)
        for _ in range(leaf_rounds):
            self.round += 1
            for i in remaining.copy():
                _, metrics = self.call(
                    i,
                    "leaf",
                    {},
                    [self.active, self.branches[self.groups[i]]],
                    self.head,
                )
                if metrics["change"] <= self.cfg.tolerance:
                    remaining.remove(i)
            self.record("leaf")
            if not remaining:
                break

    def evaluate(self):
        rows = []
        for split, ids in (("seen", self.data.seen), ("unseen", self.data.unseen)):
            for i in ids:
                stage = "seen" if split == "seen" else "adapt"
                parents = []
                active = self.flat_payload()
                if self.method == "hilora":
                    if split == "unseen":
                        probe, _ = self.call(i, "probe", {}, [self.active], self.head)
                        basis = subspace(probe["active"])
                        self.groups[i] = min(
                            self.branches,
                            key=lambda g: distance(basis, subspace(self.branches[g])),
                        )
                    parents = [self.active, self.branches[self.groups[i]]]
                    active = {}
                # FlexLoRA scores the full global product on seen clients. New
                # clients start training from the dispatched rank-r approximation.
                if self.method == "flexlora" and split == "seen":
                    active, parents = {}, [self.flex_full]
                _, metrics = self.call(
                    i, stage, active, parents, self.head, training=False
                )
                rows.append(
                    {
                        "client": i,
                        "split": split,
                        "domain": self.data.domains[i],
                        "cluster": self.groups.get(i, ""),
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
            "seen_mean": np.mean(seen),
            "seen_p10": np.percentile(seen, 10),
            "unseen_before": np.mean([r["before"] for r in unseen]),
            "unseen_after": np.mean([r["after"] for r in unseen]),
            "training_upload_bytes": self.up,
            "training_download_bytes": self.down,
        }
        if self.cfg.dataset == "domainnet":
            domain_rows = []
            for domain in sorted(set(self.data.domains)):
                part = [
                    r["before"]
                    for r in rows
                    if r["split"] == "seen" and r["domain"] == domain
                ]
                if part:
                    domain_rows.append(
                        {
                            "domain": domain,
                            "clients": len(part),
                            "seen_mean": np.mean(part),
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
        if self.method == "hilora":
            self.hierarchy()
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
                    "branches": self.branches,
                    "groups": self.groups,
                    "private": {
                        node - 1: c.state["private"].to_torch_state_dict()
                        for node, c in self.grid.clients.items()
                        if "private" in c.state
                    },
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
