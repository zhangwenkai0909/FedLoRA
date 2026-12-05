"""The same Flower ClientApp runs in the driver or in a persistent Ray actor."""

import os
import time

import torch
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from ..baselines import fedalt, feddpa, fedlora_qr
from ..local_grid import context
from .evaluation import predict
from .model import Task


class ClientWorker:
    def __init__(self, cfg, method, shared, task=None):
        self.cfg, self.method = cfg, method
        self.prompt_ids, self.instruction_ids = {}, {}
        if task is None:
            # All actors load simultaneously, including those reserved only for evaluation.
            torch.set_num_threads(min(cfg.train_cpu_threads, int(os.environ.get("OMP_NUM_THREADS", "1"))))
            torch.manual_seed(cfg.seed)
            task = Task(cfg)
        self.task = task
        self.train, self.val = shared["train"], shared["val"]
        self.tests, self.train_rows = shared["tests"], shared["train_rows"]
        self.ranks, self.local_steps = shared["ranks"], shared["local_steps"]
        self.cpu_bases = shared["qr_bases"]
        self.qr_bases = {n: q.to(task.device) for n, q in self.cpu_bases.items()}
        self.parked = False
        self.base = None
        self.app = ClientApp()
        self.app.train()(self.fit_client)
        if method == "fedlora_qr":
            self.app.train("install")(self.install_qr)

    def ready(self):
        return os.getpid()

    def park(self):
        if self.task.device.type == "cuda":
            self.task.configure({}, 0, 0)
            self.qr_bases = {}
            # Preserve bitsandbytes' device-bound quantization state.
            if self.cfg.quantization == "none":
                self.task.model.to("cpu")
            self.parked = True
            torch.cuda.empty_cache()

    def activate(self):
        if self.parked:
            if self.cfg.quantization == "none":
                self.task.model.to(self.task.device)
            self.qr_bases = {n: q.to(self.task.device) for n, q in self.cpu_bases.items()}
            self.parked = False

    def handle(self, msg, private, base):
        i = msg.metadata.dst_node_id - 1
        torch.set_num_threads(self.cfg.train_cpu_threads)
        self.round = int(msg.metadata.group_id)
        self.private = {} if private is None else {i: private}
        self.base = base
        try:
            self.activate()
            reply = self.app(msg, context(i + 1, {}))
            state = self.private.get(i)
            return reply, state if state is not private else None
        finally:
            self.private = {}
            self.base = None
            self.task.configure({}, 0, 0)

    def install_qr(self, msg, ctx):
        return fedlora_qr.install(self, msg, ctx)

    def fit_client(self, msg, ctx):
        i = ctx.node_config["id"]
        payload = msg.content["arrays"].to_torch_state_dict()
        update, metrics = self.train_client(i, payload)
        reply = RecordDict({"arrays": ArrayRecord(update), "metrics": MetricRecord(metrics)})
        return Message(reply, reply_to=msg)

    def train_client(self, i, payload):
        cfg, task = self.cfg, self.task
        rank = self.ranks[i]
        seed = cfg.seed + ((self.round - 1) * 10000 if self.method == "flora" else 0)
        fixed = self.method == "ffalora"
        if self.method == "flexlora" and rank != cfg.rank:
            payload = {
                k: v * (rank / cfg.rank) if k.endswith(".b") else v for k, v in payload.items()
            }
        steps = self.local_steps[i]
        train_seed = cfg.seed + 10000 * self.round + i
        label = f"{cfg.dataset}/{self.method} round={self.round}/{cfg.rounds} client={i}"
        if task.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(task.device)
        task.begin_progress(label, steps)
        start = time.perf_counter()
        if self.method == "feddpa":
            update, loss, tokens = feddpa.train(self, i, payload, steps, train_seed)
        elif self.method == "fedalt":
            update, loss, tokens = fedalt.train(self, i, payload, steps, train_seed)
        elif self.method == "fedlora_qr":
            fedlora_qr.configure(self, i)
            loss, tokens = task.train(self.train[i], steps, train_seed)
            update = task.factors(qr=True)
        else:
            task.configure(payload, rank, seed, fixed, self.base)
            loss, tokens = task.train(self.train[i], steps, train_seed)
            update = task.factors(fixed)
        elapsed = time.perf_counter() - start
        metrics = dict(
            train_loss=loss, tokens=tokens, steps=steps, training_time=elapsed,
            trainable_parameters=sum(p.numel() for p in task.model.parameters() if p.requires_grad),
            worker_pid=os.getpid(), peak_allocated_bytes=0, peak_reserved_bytes=0,
        )
        if task.device.type == "cuda":
            metrics.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(task.device),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(task.device))
        val = task.validation(self.val[i])
        if val is not None:
            metrics["validation_loss"] = val
        print(f"{label} finished steps={steps} training_s={elapsed:.2f} "
              f"gpu_peak_bytes={metrics['peak_allocated_bytes']}", flush=True)
        return update, metrics

    def score(self, jobs, metadata, state, batch, threads, sample_limit, profile):
        torch.set_num_threads(threads)
        private, peers, offset, shared = state
        self.activate()
        self.private = private
        cuda = self.task.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.task.device)

        def activate(i):
            if self.method == "fedlora_qr":
                fedlora_qr.configure(self, i, inference=True)
            elif self.method == "local":
                self.task.configure(private[i], self.cfg.rank, self.cfg.seed)
            elif self.method == "fedalt":
                fedalt.activate(self, i, peers[i])
            elif i in private:
                self.task.configure_pair(private[i], shared, self.cfg.seed, weight=1.0)
                return feddpa.InstanceMixer(self, i)
            else:
                self.task.configure({}, 0, 0, offset=offset)

        personal = self.method in ("fedalt", "local", "fedlora_qr") or (self.method == "feddpa" and bool(private))
        try:
            if not personal:
                self.task.configure({}, 0, 0, offset=offset)
            records, times = predict(self.task, self.tests, jobs, metadata, activate if personal else None,
                                     self.prompt_ids, batch, sample_limit, profile)
            return records, times, torch.cuda.max_memory_allocated(self.task.device) if cuda else 0
        finally:
            self.private = {}
            self.task.configure({}, 0, 0)
            if cuda:
                torch.cuda.empty_cache()
