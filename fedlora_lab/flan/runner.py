"""Single-machine Flower simulation with independent client updates and round checkpoints."""

import gc
import hashlib
import json
import math
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.supercore.task_identity import TaskIdentity

from ..aggregation import LayerState
from ..baselines import centralized, fedalt, feddpa, fedlora_qr, local
from ..local_grid import LocalGrid, context
from .data import TASKS, select_splits, validate
from .evaluation import evaluate
from .model import Task, encode


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    files = [
        p
        for p in path.iterdir()
        if p.is_file()
        and p.suffix in (".safetensors", ".bin", ".json", ".model", ".txt", ".tiktoken")
    ]
    return {p.name: file_hash(p) for p in sorted(files)}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


class Experiment:
    def __init__(self, cfg, task, data, method, folder):
        self.cfg, self.task, self.method, self.folder = cfg, task, method, folder
        self.train = [[encode(task.tokenizer, r, cfg.max_length) for r in c["train"]] for c in data]
        self.val = [
            [encode(task.tokenizer, r, cfg.max_length) for r in c["validation"]] for c in data
        ]
        self.train_rows = [c["train"] for c in data]
        self.private = {}
        self.qr_bases, self.qr_fingerprints = {}, {}
        if method == "fedlora_qr":
            self.qr_bases, self.qr_fingerprints = fedlora_qr.build_bases(task)
        self.peers = [{} for _ in data]
        self.tests = [c["test"] for c in data]
        self.ranks = [cfg.rank] * cfg.clients
        if method == "flexlora" and cfg.flex_ranks:
            self.ranks = cfg.flex_ranks
        elif method == "fedlora_qr" and cfg.qr_ranks:
            self.ranks = cfg.qr_ranks
        self.layers = {
            n: LayerState(p.shape, cfg.seed + j, torch.zeros(p.shape) if method not in ("fedalt", "local", "fedlora_qr") else torch.empty(0))
            for j, (n, p) in enumerate(task.layers.items())
        }
        if max(self.ranks) > min(min(layer.shape) for layer in self.layers.values()):
            raise ValueError("LoRA rank exceeds projection dimensions")
        self.batch = cfg.micro_batch * cfg.accumulation
        self.local_steps = [math.ceil(len(rows) / self.batch) * cfg.epochs for rows in self.train]
        self.central_steps = (
            cfg.rounds * sum(self.local_steps)
            if cfg.budget == "compute_matched"
            else cfg.central_epochs * math.ceil(sum(map(len, self.train)) / self.batch)
        )
        self.completed = 0
        self.opt_state = self.scaler_state = None
        self.merged = {}
        self.merged_version = 0
        self.client = ClientApp()
        self.client.train()(self.fit_client)
        if method == "fedlora_qr":
            self.client.train("install")(self.install_qr)
        self.grid = LocalGrid({}, self.client, cfg.clients)
        self.up = self.down = 0

    def install_qr(self, msg, ctx):
        return fedlora_qr.install(self, msg, ctx)

    def fit_client(self, msg, ctx):
        i = ctx.node_config["id"]
        payload = msg.content["arrays"].to_torch_state_dict()
        update, metrics = self.train_client(i, payload)
        reply = RecordDict({"arrays": ArrayRecord(update), "metrics": MetricRecord(metrics)})
        return Message(reply, reply_to=msg)

    def train_client(self, i, payload):
        rank = self.ranks[i]
        cfg = self.cfg
        seed = cfg.seed
        if self.method == "flora":
            seed += (self.round - 1) * 10000
            if self.round > 1 and self.merged_version != self.round - 1:
                if self.merged_version != self.round - 2:
                    raise RuntimeError("Skipped a stacked broadcast")
                self.merged = {
                    n: self.merged.get(n, 0) + payload[n + ".stack_b"] @ payload[n + ".stack_a"]
                    for n in self.layers
                }
                self.merged_version = self.round - 1
        fixed = self.method == "ffalora"
        # Server factors are expressed in alpha/default_rank units. Convert
        # dispatched B to alpha/client_rank units before heterogeneous training.
        if self.method == "flexlora" and rank != cfg.rank:
            payload = {
                k: v * (rank / cfg.rank) if k.endswith(".b") else v for k, v in payload.items()
            }
        base = self.offset(self.merged) if self.merged else None
        start = time.perf_counter()
        steps = self.local_steps[i]
        train_seed = cfg.seed + 10000 * self.round + i
        if self.method == "feddpa":
            update, loss, tokens = feddpa.train(self, i, payload, steps, train_seed)
        elif self.method == "fedalt":
            update, loss, tokens = fedalt.train(self, i, payload, steps, train_seed)
        elif self.method == "fedlora_qr":
            fedlora_qr.configure(self, i)
            loss, tokens = self.task.train(self.train[i], steps, train_seed)
            update = self.task.factors(qr=True)
        else:
            self.task.configure(payload, rank, seed, fixed, base)
            loss, tokens = self.task.train(self.train[i], steps, train_seed)
            update = self.task.factors(fixed)
        metrics = dict(
            train_loss=loss,
            tokens=tokens,
            steps=self.local_steps[i],
            training_time=time.perf_counter() - start,
            trainable_parameters=self.count(),
        )
        val = self.task.validation(self.val[i])
        if val is not None:
            metrics["validation_loss"] = val
        return update, metrics

    def count(self):
        return sum(p.numel() for p in self.task.model.parameters() if p.requires_grad)

    def offset(self, unscaled):
        return {n: d * (self.cfg.alpha / self.cfg.rank) for n, d in unscaled.items()}

    def global_model(self):
        self.task.configure(
            {}, 0, 0, offset=self.offset({n: s.delta for n, s in self.layers.items()})
        )

    def metadata(self):
        return dict(
            experiment_id=self.folder.name,
            algorithm=self.method,
            model=self.cfg.model_name,
            dataset=self.cfg.dataset,
            seed=self.cfg.seed,
            round=self.round,
            learning_rate=self.cfg.lr,
            budget=self.cfg.budget,
        )

    def federate(self):
        updates, logs = [], []
        weights = [len(r) / sum(map(len, self.train)) for r in self.train]
        aggregate_method = "fedit" if self.method == "feddpa" else self.method
        for i, rank in enumerate(self.ranks):
            payload = self.peers[i] if self.method in ("fedalt", "fedlora_qr") else {
                f"{n}.{k}": v.contiguous()
                for n, s in self.layers.items()
                for k, v in s.dispatch(aggregate_method, rank).items()
            }
            arrays = ArrayRecord(payload)
            rec = RecordDict({"arrays": arrays})
            msg = Message(rec, dst_node_id=i + 1, message_type="train")
            (reply,) = self.grid.send_and_receive([msg])
            if reply.has_error():
                raise RuntimeError(str(reply.error))
            result = reply.content["arrays"]
            update = result.to_torch_state_dict()
            if self.method == "flexlora" and rank != self.cfg.rank:
                update = {
                    k: v * (self.cfg.rank / rank) if k.endswith(".b") else v
                    for k, v in update.items()
                }
            updates.append(update)
            logs.append(
                {
                    **self.metadata(),
                    "client_id": i,
                    "task_name": TASKS[self.cfg.dataset][i],
                    "local_epochs": self.cfg.epochs,
                    "examples": len(self.train[i]),
                    "lora_rank": rank,
                    "validation_loss": None,
                    **dict(reply.content["metrics"]),
                    "uplink_bytes": result.count_bytes(),
                    "downlink_bytes": arrays.count_bytes(),
                }
            )
        start = time.perf_counter()
        if self.method == "fedlora_qr":
            fedlora_qr.aggregate_and_deliver(self, updates, weights, logs)
            return logs, time.perf_counter() - start
        if self.method == "fedalt":
            self.peers = fedalt.other_clients(updates)
            return logs, time.perf_counter() - start
        for n, s in self.layers.items():
            keys = ["b"] if self.method == "ffalora" else ["a", "b"]
            s.aggregate(aggregate_method, [{k: u[n + "." + k] for k in keys} for u in updates], weights)
            if self.method == "flexlora":
                # The dense delta retains the full evaluation model.
                s.a = s.a[: max(self.ranks)].contiguous().clone()
                s.b = s.b[:, : max(self.ranks)].contiguous().clone()
        return logs, time.perf_counter() - start

    def score(self, folder):
        def activate(i):
            if self.method == "fedlora_qr":
                fedlora_qr.configure(self, i, inference=True)
            elif self.method == "local":
                self.task.configure(self.private[i], self.cfg.rank, self.cfg.seed)
            elif self.method == "fedalt":
                fedalt.activate(self, i, self.peers[i])
            elif i in self.private:
                self.task.configure_pair(self.private[i], shared, self.cfg.seed, weight=1.0)
                return feddpa.InstanceMixer(self, i)
            else:
                self.global_model()  # FedDPA warm-up round has only a shared adapter.

        shared = {}
        if self.method == "feddpa":
            shared = {f"{n}.{k}": getattr(s, k) for n, s in self.layers.items() for k in ("a", "b")}
        personal = self.method in ("fedalt", "local", "fedlora_qr") or (self.method == "feddpa" and bool(self.private))
        if not personal:
            self.global_model()
        return evaluate(self.task, self.tests, folder, self.metadata(),
                        activate=activate if personal else None, own_task_only=self.method == "local")

    def restore(self, checkpoint):
        if self.qr_bases and checkpoint.get("qr_fingerprints") != self.qr_fingerprints:
            raise ValueError("Cannot restore P in a different public QR basis")
        self.completed = checkpoint["round"]
        self.round = self.completed
        for n, s in self.layers.items():
            s.a, s.b, s.delta = checkpoint["layers"][n]
        self.private = checkpoint.get("private", {})
        self.peers = checkpoint.get("peers", self.peers)
        self.merged = checkpoint["client_base"]
        self.merged_version = checkpoint["client_version"]
        self.opt_state, self.scaler_state = checkpoint["optimizer"], checkpoint["scaler"]

    def execute(self, grid, ctx):
        self.grid = grid
        for self.round in range(self.completed + 1, self.cfg.rounds + 1):
            if self.task.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if self.method == "centralized":
                logs, elapsed = centralized.train_round(self)
            elif self.method == "local":
                logs, elapsed = local.train_round(self)
            else:
                logs, elapsed = self.federate()
            destination = self.folder / f"round-{self.round:03d}"
            with tempfile.TemporaryDirectory(dir=self.folder) as scratch:
                stage = Path(scratch) / "complete"
                stage.mkdir()
                result = self.score(stage)
                # Numerical rank of the complete deployed update, including FLoRA history.
                ranks = {
                    n: int(torch.linalg.matrix_rank(s.delta.to(self.task.device)).item())
                    for n, s in self.layers.items() if self.method not in ("fedalt", "local", "fedlora_qr")
                }
                peak = torch.cuda.max_memory_allocated() if self.task.device.type == "cuda" else 0
                dump(
                    stage / "round.json",
                    {
                        **self.metadata(),
                        "training": logs,
                        "aggregation_time": elapsed,
                        "global_numerical_rank": ranks,
                        "peak_gpu_memory": peak,
                        "mean_rouge1": result["mean_rouge1"],
                        "P": result["P"], "TTP": result["TTP"],
                    },
                )
                torch.save(
                    dict(
                        private=self.private, peers=self.peers, qr_fingerprints=self.qr_fingerprints,
                        round=self.round,
                        signature=self.signature,
                        layers={n: (s.a, s.b, s.delta) for n, s in self.layers.items()},
                        optimizer=self.opt_state,
                        scaler=self.scaler_state,
                        client_base=self.merged,
                        client_version=self.merged_version,
                    ),
                    stage / "checkpoint.pt",
                )
                stage.rename(destination)
            if self.cfg.keep_checkpoints > 0 and self.round > self.cfg.keep_checkpoints:
                old = self.folder / f"round-{self.round - self.cfg.keep_checkpoints:03d}" / "checkpoint.pt"
                old.unlink(missing_ok=True)
            print(f"{destination}: ROUGE-1 {result['mean_rouge1']:.4f}", flush=True)


def run(cfg, methods, resume, evaluation, inspect=False):
    for name in ("model_path", "data_root", "output"):
        setattr(cfg, name, str(Path(getattr(cfg, name)).expanduser().resolve()))
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    path = Path(cfg.model_path)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing local model at {path}. See the authorized hf download command in README."
        )
    snapshot = identity(path)
    if cfg.model_name == "meta-llama/Llama-3.2-1B":
        if (
            snapshot.get("model.safetensors")
            != "68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a"
        ):
            raise ValueError("Expected the pinned official Llama-3.2-1B Base safetensors snapshot")
        for file, expected in {
            "config.json": "83b8b2aebb1a987b3802dae75fb9470234a3aaaf",
            "tokenizer.json": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8",
            "tokenizer_config.json": "cb9ec25536e44d86778b10509d3e5bdca459a5cf",
        }.items():
            raw = (path / file).read_bytes()
            if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != expected:
                raise ValueError(f"Unexpected official model file: {file}")
    task = Task(cfg)
    if max(cfg.flex_ranks or cfg.qr_ranks or [cfg.rank]) > min(min(p.shape) for p in task.layers.values()):
        raise ValueError("LoRA rank exceeds projection dimensions")
    root = Path(cfg.data_root) / cfg.dataset
    if not (root / "manifest.json").exists():
        raise FileNotFoundError(
            f"Prepare {cfg.dataset} with python -m fedlora_lab.flan.data prepare --root {cfg.data_root} --dataset {cfg.dataset}"
        )
    clients = validate(root, cfg.dataset)
    splits = select_splits(clients, cfg)
    lengths = {
        k: max(
            len(task.tokenizer.encode(r["output"], add_special_tokens=False)) + 1
            for c in clients
            for r in c[k]
        )
        for k in ("train", "test")
    }
    # A fixed budget chosen from the training data only. Persist any explicit override.
    cfg.generation_tokens = (
        max(cfg.generation_tokens, lengths["train"]) if cfg.auto_length else cfg.generation_tokens
    )
    if cfg.max_length + cfg.generation_tokens > task.model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation budget exceeds model context")
    print(
        f"Reference tokens incl. EOS: {lengths}; generation budget {cfg.generation_tokens}",
        flush=True,
    )
    package = Path(__file__).resolve().parents[1]
    code_paths = [
        *sorted((package / "flan").glob("*.py")),
        *sorted((package / "baselines").glob("*.py")),
        *(package / f for f in ["local_grid.py", "lora.py", "aggregation.py"]),
    ]
    cfg_dict = vars(cfg).copy()
    cfg_dict.update(
        actual_dtype=str(task.dtype),
        model_files=snapshot,
        code_files={str(p.relative_to(package)): file_hash(p) for p in code_paths},
        answer_max_tokens=lengths,
        model_parameters=sum(p.numel() for p in task.model.parameters()),
        runtime=dict(
            python=platform.python_version(),
            transformers=version("transformers"),
            flower=version("flwr"),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(task.device) if task.device.type == "cuda" else "cpu",
        ),
        data_manifest=file_hash(root / "manifest.json"),
        target_modules=["q_proj", "v_proj"],
        template="alpaca_short",
        loss="response_and_eos",
        framework=torch.__version__,
    )
    if inspect:
        print(
            json.dumps(
                {
                    **cfg_dict,
                    "tasks": [
                        {
                            "client": i,
                            "task": TASKS[cfg.dataset][i],
                            **{k: len(v) for k, v in c.items()},
                        }
                        for i, c in enumerate(splits)
                    ],
                },
                indent=2,
            )
        )
        return
    TaskIdentity.run_id, TaskIdentity.task_id, TaskIdentity.node_id = 1, 1, 0
    output = Path(cfg.output)
    if not (resume or evaluation):
        output.mkdir(parents=True, exist_ok=True)
    for method in methods:
        existing = resume or evaluation
        folder = (
            existing.parent.parent
            if existing
            else Path(tempfile.mkdtemp(prefix=method + "-", dir=output))
        )
        config = {**cfg_dict, "algorithm": method}
        signature = hashlib.sha256(
            json.dumps(
                {k: v for k, v in config.items() if k not in ("model_path", "data_root", "output")},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        experiment = Experiment(cfg, task, splits, method, folder)
        experiment.signature = signature
        if existing:
            checkpoint = torch.load(existing, map_location="cpu", weights_only=True)
            if checkpoint["signature"] != signature:
                raise ValueError("Checkpoint protocol, model, device or data mismatch")
            experiment.restore(checkpoint)
            del checkpoint
        else:
            dump(folder / "config.json", config)
            dump(
                folder / "budget.json",
                dict(
                    client_optimizer_steps_per_round=experiment.local_steps,
                    federated_total_steps=sum(experiment.local_steps) * cfg.rounds,
                    central_total_steps=experiment.central_steps,
                    effective_batch_size=experiment.batch,
                    client_ranks=experiment.ranks,
                    public_basis_bytes=sum(q.numel() * q.element_size() for q in experiment.qr_bases.values()),
                    train_examples=list(map(len, experiment.train)),
                    validation_examples=list(map(len, experiment.val)),
                    test_examples=list(map(len, experiment.tests)),
                ),
            )
        print(f"Experiment: {folder}", flush=True)
        if evaluation:
            target = Path(tempfile.mkdtemp(prefix="eval-", dir=folder))
            experiment.score(target)
            print(target)
        else:
            if resume and (folder / f"round-{experiment.completed + 1:03d}").exists():
                raise ValueError("Resume the latest complete round")
            server = ServerApp()
            server.main()(experiment.execute)
            server(experiment.grid, context(0, {}))
            del server
        del experiment
        gc.collect()
