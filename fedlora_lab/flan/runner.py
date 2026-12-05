"""Single-machine Flower simulation with independent client updates and round checkpoints."""

import gc
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Message, RecordDict
from flwr.serverapp import ServerApp
from flwr.supercore.task_identity import TaskIdentity

from ..aggregation import LayerState
from ..baselines import centralized, fedalt, fedlora_qr, local
from ..local_grid import LocalGrid, context
from .data import TASKS, select_splits, validate
from .client import ClientWorker
from .evaluation import compare_predictions, finish, jobs_for
from .protocol import ResourceBudgetError, cpu_capacity, digest, execution_defaults, protocol, signature, verify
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
        execution_defaults(cfg)
        self.cfg, self.task, self.method, self.folder = cfg, task, method, folder
        self.train = [[encode(task.tokenizer, r, cfg.max_length) for r in c["train"]] for c in data]
        self.val = [
            [encode(task.tokenizer, r, cfg.max_length) for r in c["validation"]] for c in data
        ]
        self.train_rows = [c["train"] for c in data]
        self.private = {}
        self.qr_bases, self.qr_fingerprints = {}, {}
        if method == "fedlora_qr":
            # QR basis fingerprints bind the exact legacy single-thread decomposition.
            previous_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                self.qr_bases, self.qr_fingerprints = fedlora_qr.build_bases(task)
            finally:
                torch.set_num_threads(previous_threads)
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
        self.grid = LocalGrid(None, cfg.clients)

    @property
    def label(self):
        return f"{self.cfg.dataset}/{self.method} round={self.round}/{self.cfg.rounds}"

    @contextmanager
    def execution(self, parallel, *, eval_width=None, eval_threads=None, evaluation_only=False):
        cfg = self.cfg
        eval_width = min(eval_width or cfg.parallel_eval_clients, cfg.clients)
        eval_threads = eval_threads or cfg.eval_cpu_threads
        train_width = min(cfg.parallel_clients, cfg.clients) if parallel and not evaluation_only else 1
        slots = max(train_width, eval_width)
        remote_count = slots if parallel else slots - 1
        self.grid.train_width = train_width
        # Phase budgets are shared on this dedicated single node. Reserve enough total Ray
        # CPUs for the busiest phase, even when fewer eval actors use more threads each.
        remote_eval = eval_width if parallel else eval_width - 1
        remote_train = train_width if parallel and not evaluation_only else 0
        cpus = max(cfg.worker_cpus, math.ceil(remote_eval * eval_threads / max(1, remote_count)),
                   math.ceil(remote_train * cfg.train_cpu_threads / max(1, remote_count)))
        reservation = remote_count * cpus + (0 if parallel else eval_threads)
        need = max(reservation, eval_width * eval_threads,
                   1 if evaluation_only else max(cfg.aggregation_cpu_threads, train_width * cfg.train_cpu_threads))
        if need > cpu_capacity():
            raise ResourceBudgetError(f"Phase requires {need} CPUs, process quota/affinity allows {cpu_capacity()}")
        shared = dict(train=self.train, val=self.val, train_rows=self.train_rows, tests=self.tests,
                      ranks=self.ranks, local_steps=self.local_steps, qr_bases=self.qr_bases)
        if parallel:
            self.task = None
            gc.collect()
            if cfg.device.startswith("cuda"):
                torch.cuda.empty_cache()
        else:
            self.grid.worker = ClientWorker(cfg, self.method, shared, self.task)
        try:
            if remote_count:
                with self.grid.workers(ClientWorker, cfg, self.method, shared, remote_count, cpus, slots):
                    yield
            else:
                yield
        finally:
            self.grid.worker = None

    def count(self):
        return sum(p.numel() for p in self.task.model.parameters() if p.requires_grad)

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

    def collect_clients(self):
        """Take one round snapshot and wait for every logical client before consuming replies."""
        updates, logs, messages = [], [], []
        aggregate_method = "fedit" if self.method == "feddpa" else self.method
        base = None
        if self.method == "flora" and self.round > 1:
            # The server already accumulated the same stacked product in the previous round.
            self.merged = {n: s.delta for n, s in self.layers.items()}
            self.merged_version = self.round - 1
            base = {n: d * (self.cfg.alpha / self.cfg.rank) for n, d in self.merged.items()}
        for i, rank in enumerate(self.ranks):
            if self.method == "local":
                payload = self.private.get(i, {})
            elif self.method in ("fedalt", "fedlora_qr"):
                payload = self.peers[i]
            else:
                payload = {
                    f"{n}.{k}": v.contiguous()
                    for n, s in self.layers.items()
                    for k, v in s.dispatch(aggregate_method, rank).items()
                }
            messages.append(Message(RecordDict({"arrays": ArrayRecord(payload)}), dst_node_id=i + 1,
                                    message_type="train", group_id=str(self.round)))
        private = self.private if self.method in ("fedalt", "feddpa", "fedlora_qr") else {}
        replies = self.grid.send_and_receive(messages, private, base, self.label)
        for i, (reply, state) in enumerate(replies):
            rank = self.ranks[i]
            result = reply.content["arrays"]
            update = result.to_torch_state_dict()
            if state is not None:
                self.private[i] = state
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
                    "uplink_bytes": result.count_bytes() if self.method != "local" else 0,
                    "downlink_bytes": messages[i].content["arrays"].count_bytes() if self.method != "local" else 0,
                }
            )
        return updates, logs

    def federate(self):
        updates, logs = self.collect_clients()
        torch.set_num_threads(self.cfg.aggregation_cpu_threads)
        start = time.perf_counter()
        total = sum(map(len, self.train))
        weights = [len(rows) / total for rows in self.train]
        aggregate_method = "fedit" if self.method == "feddpa" else self.method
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

    @property
    def eval_mode(self):
        if self.method == "local":
            return "local"
        if self.method in ("fedalt", "fedlora_qr") or (self.method == "feddpa" and self.private):
            return "personalized"
        return "global"

    def score(self, folder, *, clients=None, samples=None, batch=None, width=None, threads=None, profile=False):
        torch.set_num_threads(threads or self.cfg.eval_cpu_threads)
        offset = {}
        if self.method not in ("fedalt", "local", "fedlora_qr"):
            if self.method != "feddpa" or len(self.private) < self.cfg.clients:
                offset = {n: s.delta * (self.cfg.alpha / self.cfg.rank) for n, s in self.layers.items()}
        shared = {}
        if self.method == "feddpa":
            shared = {f"{n}.{k}": getattr(s, k) for n, s in self.layers.items() for k in ("a", "b")}
        splits = self.tests[:clients]
        mode, metadata = self.eval_mode, self.metadata()
        jobs = jobs_for(mode, len(splits))
        parts = self.grid.evaluate(jobs, width or self.cfg.parallel_eval_clients, metadata,
                                   (self.private, self.peers, offset, shared),
                                   batch or self.cfg.eval_batch_size or self.cfg.micro_batch,
                                   threads or self.cfg.eval_cpu_threads, samples, profile)
        return finish(parts, splits, mode, folder, metadata, samples)

    def restore(self, checkpoint):
        if self.qr_bases and checkpoint.get("qr_fingerprints") != self.qr_fingerprints:
            raise ValueError("Cannot restore P in a different public QR basis")
        self.completed = checkpoint["round"]
        self.round = self.completed
        if not 1 <= self.completed <= self.cfg.rounds or checkpoint["layers"].keys() != self.layers.keys():
            raise ValueError("Checkpoint round or layer set mismatch")
        for n, s in self.layers.items():
            s.a, s.b, s.delta = checkpoint["layers"][n]
        self.private, self.peers = checkpoint["private"], checkpoint["peers"]
        owners = set(range(self.cfg.clients)) if self.method in ("local", "fedalt", "fedlora_qr") else set()
        if self.method == "feddpa" and self.completed > 1:
            owners = {i for i, steps in enumerate(self.local_steps) if steps // 2}
        if set(self.private) != owners or len(self.peers) != self.cfg.clients:
            raise ValueError("Incomplete checkpoint client state")
        self.merged = checkpoint["client_base"]
        self.merged_version = checkpoint["client_version"]
        self.opt_state, self.scaler_state = checkpoint["optimizer"], checkpoint["scaler"]
        if self.method == "centralized" and (self.opt_state is None or self.scaler_state is None):
            raise ValueError("Incomplete centralized optimizer/scaler checkpoint state")

    def execute(self, grid, ctx):
        self.grid = grid
        started = time.perf_counter()
        cuda = self.cfg.device.startswith("cuda")
        for self.round in range(self.completed + 1, self.cfg.rounds + 1):
            torch.set_num_threads(self.cfg.train_cpu_threads)
            if self.grid.actors:
                import ray
                active_train = self.grid.train_width if self.grid.worker is None else 0
                ray.get([a.park.remote() for a in self.grid.actors[active_train:]])
            round_start = time.perf_counter()
            print(f"{self.label} started", flush=True)
            if cuda:
                torch.cuda.reset_peak_memory_stats(self.cfg.device)
            if self.method == "centralized":
                logs, elapsed = centralized.train_round(self)
            elif self.method == "local":
                logs, elapsed = local.train_round(self)
            else:
                logs, elapsed = self.federate()
            training_wall = time.perf_counter() - round_start - elapsed
            sum_training = sum(row["training_time"] for row in logs)
            train_peak = max(row.get("peak_allocated_bytes", 0) for row in logs)
            if cuda:
                train_peak = max(train_peak, torch.cuda.max_memory_allocated(self.cfg.device))
            destination = self.folder / f"round-{self.round:03d}"
            with tempfile.TemporaryDirectory(dir=self.folder) as scratch:
                stage = Path(scratch) / "complete"
                stage.mkdir()
                begin_eval = time.perf_counter()
                result, eval_peak = self.score(stage)
                evaluation_time = time.perf_counter() - begin_eval
                # Numerical rank of the complete deployed update, including FLoRA history.
                ranks = {
                    n: int(torch.linalg.matrix_rank(s.delta.to(self.cfg.device)).item())
                    for n, s in self.layers.items() if self.method not in ("fedalt", "local", "fedlora_qr")
                }
                peak = max(train_peak, eval_peak, torch.cuda.max_memory_allocated(self.cfg.device) if cuda else 0)
                if cuda and self.grid.actors:
                    torch.cuda.empty_cache()  # Release driver-side rank/SVD workspace for the next round.
                dump(
                    stage / "round.json",
                    {
                        **self.metadata(),
                        "training": logs,
                        "ray_actor_count": len(self.grid.actors),
                        "training_wall_seconds": training_wall,
                        "client_training_seconds_sum": sum_training,
                        "aggregation_time": elapsed,
                        "evaluation_time": evaluation_time,
                        "evaluation_peak_allocated_bytes": eval_peak,
                        "global_numerical_rank": ranks,
                        "peak_gpu_memory": peak,
                        "mean_rouge1": result["mean_rouge1"],
                        "P": result["P"], "TTP": result["TTP"],
                    },
                )
                dump(stage / "execution.json", self.audit)
                torch.save(
                    dict(
                        private=self.private, peers=self.peers, qr_fingerprints=self.qr_fingerprints,
                        round=self.round,
                        signature=self.signature, run_config=self.audit["config"],
                        origin_signature=self.audit["origin_signature"],
                        layers={n: (s.a, s.b, s.delta) for n, s in self.layers.items()},
                        optimizer=self.opt_state,
                        scaler=self.scaler_state,
                        client_base=self.merged,
                        client_version=self.merged_version,
                    ),
                    stage / "checkpoint.pt",
                )
                stage.rename(destination)
            if self.cfg.keep_checkpoints > 0 and self.round - self.cfg.keep_checkpoints > self.completed:
                old = self.folder / f"round-{self.round - self.cfg.keep_checkpoints:03d}" / "checkpoint.pt"
                old.unlink(missing_ok=True)
            wall = time.perf_counter() - started
            eta = wall * (self.cfg.rounds - self.round) / (self.round - self.completed)
            print(f"{self.label} training_wall_s={training_wall:.2f} client_sum_s={sum_training:.2f} "
                  f"aggregation_s={elapsed:.2f} evaluation_s={evaluation_time:.2f} "
                  f"elapsed_s={wall:.2f} eta_s={eta:.2f} process_peak_bytes={peak} "
                  f"{destination}: ROUGE-1 {result['mean_rouge1']:.4f}", flush=True)


def run(cfg, methods, resume, evaluation, inspect=False, *, benchmark=None):
    execution_defaults(cfg)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("model_path", "data_root", "output"):
        setattr(cfg, name, str(Path(getattr(cfg, name)).expanduser().resolve()))
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.train_cpu_threads)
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
            ray=version("ray"),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(task.device) if task.device.type == "cuda" else "cpu",
        ),
        data_manifest=file_hash(root / "manifest.json"),
        target_modules=["q_proj", "v_proj"],
        template="alpaca_short",
        loss="response_and_eos",
        framework=str(torch.__version__),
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
        full_signature = signature(config)
        if task is None:
            task = Task(cfg)
        experiment = Experiment(cfg, task, splits, method, folder)
        experiment.signature = full_signature
        experiment.audit = dict(config=config, signature=full_signature, source_digest=digest(config["code_files"]),
                                protocol_digest=digest(protocol(config)), origin_signature=full_signature)
        needs_check = False
        if existing:
            checkpoint = torch.load(existing, map_location="cpu", weights_only=True)
            origin = json.loads((folder / "config.json").read_text())
            previous = verify(checkpoint, origin, config)
            experiment.audit["origin_signature"] = signature(origin)
            if "run_config" in checkpoint:
                audit_record = json.loads((existing.parent / "execution.json").read_text())
                if (audit_record["signature"] != checkpoint["signature"] or previous != audit_record["config"]
                        or audit_record["origin_signature"] != checkpoint["origin_signature"]):
                    raise ValueError("Checkpoint and round execution record mismatch")
            if existing.parent.name != f"round-{checkpoint['round']:03d}":
                raise ValueError("Checkpoint round mismatch")
            if resume and any(p.is_dir() and p.name[6:].isdigit() and int(p.name[6:]) > checkpoint["round"]
                              for p in folder.glob("round-*")):
                raise ValueError("Resume the latest complete round")
            if checkpoint["signature"] != full_signature:
                experiment.audit.update(previous_config=previous, previous_signature=checkpoint["signature"],
                                        previous_source_digest=digest(previous["code_files"]),
                                        restored_round=checkpoint["round"])
                needs_check = True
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
        if benchmark is not None:
            task = None  # Allow execution() to release the GPU bootstrap before Ray starts.
            return benchmark(experiment)
        parallel = (cfg.parallel_eval_clients > 1 if evaluation else
                    min(cfg.parallel_clients, cfg.clients) > 1 and method != "centralized")
        if parallel:
            # Release the bootstrap model before the first actor allocates its model.
            task = None
        with experiment.execution(parallel, evaluation_only=bool(evaluation)):
            if evaluation:
                target = Path(tempfile.mkdtemp(prefix="eval-", dir=folder))
                experiment.score(target)
                dump(target / "execution.json", experiment.audit)
                if (existing.parent / "predictions.jsonl").is_file():
                    diff = compare_predictions(existing.parent, target, experiment.tests, experiment.eval_mode)
                    dump(target / "comparison.json", diff)
                    print(f"Re-evaluation changed {diff['changed_texts']}/{diff['samples']} texts; "
                          f"P delta={diff['P_delta']} TTP delta={diff['TTP_delta']}", flush=True)
                print(target)
            else:
                if resume and needs_check and experiment.completed < cfg.rounds:
                    target = Path(tempfile.mkdtemp(prefix="migration-", dir=folder))
                    dump(target / "execution.json", experiment.audit)
                    result, _ = experiment.score(target)
                    diff = compare_predictions(existing.parent, target, experiment.tests, experiment.eval_mode)
                    historical = json.loads((existing.parent / "evaluation.json").read_text())
                    diff["same_saved_metrics"] = all(result[k] == historical[k] for k in
                        ("P", "TTP", "cross_client_matrix", "mean_rouge1", "worst_rouge1", "std_rouge1"))
                    dump(target / "comparison.json", diff)
                    if diff["changed_texts"] or diff["max_sample_rouge1_delta"] or not diff["same_saved_metrics"]:
                        raise ValueError(f"Migration evaluation differs from completed round; see {target}")
                    experiment.audit["migration_check"] = target.name
                server = ServerApp()
                server.main()(experiment.execute)
                server(experiment.grid, context(0, {}))
                del server
        del experiment
        gc.collect()
