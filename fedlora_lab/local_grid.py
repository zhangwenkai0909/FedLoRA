"""Deliver Flower messages locally, optionally through persistent single-threaded Ray actors."""

import os
from contextlib import contextmanager

from flwr.app import Context, RecordDict

from .flan.protocol import ResourceBudgetError


def context(node, cfg):
    return Context(
        run_id=1, node_id=node, node_config={"id": node - 1},
        state=RecordDict(), run_config=cfg,
    )


class LocalGrid:
    def __init__(self, worker, num_clients):
        self.worker = worker
        self.clients = range(1, num_clients + 1)
        self.actors = []

    def get_node_ids(self):
        return self.clients

    @contextmanager
    def workers(self, worker_class, cfg, method, shared, count, cpus, slots):
        """Own one cohort for training and evaluation on this node."""
        os.environ.setdefault("RAY_DEDUP_LOGS_ALLOW_REGEX", r"round=\d+/\d+")
        import ray

        gpu = cfg.device.startswith("cuda")
        # Ray's resource precision is 1/10000. Round down so six actors fit on one GPU.
        share = (10000 // slots) / 10000 if gpu else 0
        print(f"{cfg.dataset}/{method} actors={count} logical_cpus_per_actor={cpus} "
              f"logical_gpus_per_actor={share}", flush=True)
        owned = not ray.is_initialized()
        try:
            if owned:
                ray.init(address="local", include_dashboard=False, num_gpus=int(gpu))
            available = ray.available_resources()
            if available.get("CPU", 0) < cpus * count or (gpu and available.get("GPU", 0) < 1):
                raise ResourceBudgetError(f"{count} actors need {cpus * count} logical CPUs "
                                          f"and {int(gpu)} GPU, Ray has {available}")
            actor = ray.remote(num_cpus=cpus, num_gpus=share,
                               runtime_env={"env_vars": {"OMP_NUM_THREADS": str(cpus),
                                            "MKL_NUM_THREADS": str(cpus), "TOKENIZERS_PARALLELISM": "false"}},
                               max_restarts=0, max_task_retries=0)(worker_class)
            data = ray.put(shared)
            for _ in range(count):
                self.actors.append(actor.remote(cfg, method, data))
            ready = [a.ready.remote() for a in self.actors]
            for i, ref in enumerate(ready):
                try:
                    ray.get(ref)
                except Exception as exc:
                    raise RuntimeError(f"Actor {i} failed before client dispatch: {exc}") from exc
            yield
        finally:
            try:
                for actor in self.actors:
                    ray.kill(actor, no_restart=True)
            finally:
                self.actors.clear()
                if owned:
                    ray.shutdown()

    def send_and_receive(self, messages, private, base, label):
        """Return all replies in node order. Ray ActorPool queues work until an actor is free."""
        messages = list(messages)
        ids = [msg.metadata.dst_node_id - 1 for msg in messages]
        if sorted(ids) != list(range(len(self.clients))):
            raise ValueError(f"Expected one message per client, received {ids}")
        replies = {}
        waiting = ids.copy()
        active = {}

        def status():
            print(f"{label} running={sorted(active)} queued={waiting}", flush=True)

        def receive(response):
            reply, state = response
            i = reply.metadata.src_node_id - 1
            if i not in active or reply.has_error():
                raise RuntimeError(f"{label} client {i}: {reply.error if reply.has_error() else 'unexpected reply'}")
            replies[i] = reply, state
            del active[i]
            status()

        if self.worker is None:
            import ray
            from ray.util.actor_pool import ActorPool

            shared_base = ray.put(base) if base else None

            def submit(actor, msg):
                i = msg.metadata.dst_node_id - 1
                waiting.remove(i)
                ref = actor.handle.remote(msg, private.get(i), shared_base)
                active[i] = ref
                return ref

            pool = ActorPool(self.actors[:self.train_width])
            results = pool.map_unordered(submit, messages)
            status()
            try:
                for response in results:
                    receive(response)
            except Exception:
                # ActorPool can assign the next job before surfacing an actor death.
                # Identify the failed *call* even if the worker never returned a message.
                ready, _ = ray.wait(list(active.values()), num_returns=len(active), timeout=0)
                for i, ref in active.items():
                    if ref in ready:
                        try:
                            ray.get(ref)
                        except Exception as exc:
                            raise RuntimeError(f"{label} client {i} failed: {exc}") from exc
                raise
        else:
            for i, msg in zip(ids, messages, strict=True):
                waiting.remove(i)
                active[i] = None
                status()
                try:
                    receive(self.worker.handle(msg, private.get(i), base))
                except Exception as exc:
                    raise RuntimeError(f"{label} client {i} failed: {exc}") from exc
        if waiting or active or len(replies) != len(ids):
            raise RuntimeError(f"{label} incomplete replies: {sorted(replies)}")
        return [replies[i] for i in sorted(replies)]

    def evaluate(self, jobs, width, metadata, state, *options):
        width = min(width, len(jobs))
        groups = [jobs[i::width] for i in range(width)]
        local = self.worker is not None
        if not self.actors:
            return [self.worker.score(groups[0], metadata, state, *options)]
        import ray
        from ray.util.actor_pool import ActorPool

        remote_count = width - int(local)
        ray.get([a.park.remote() for a in self.actors[remote_count:]])
        parts = []
        if remote_count:
            shared = ray.put(state)
            pool = ActorPool(self.actors[:remote_count])
            results = pool.map_unordered(lambda actor, group: actor.score.remote(
                group, metadata, shared, *options), groups[int(local):])
        if local:
            parts.append(self.worker.score(groups[0], metadata, state, *options))
        if remote_count:
            parts.extend(results)
        return parts
