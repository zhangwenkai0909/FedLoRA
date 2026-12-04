"""Frozen causal LM, swappable Q/V adapters and response-only training."""

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from ..lora import initialize
from .data import prompt


def encode(tokenizer, row, limit):
    prefix = tokenizer.encode(prompt(row), add_special_tokens=True)
    answer = tokenizer.encode(row["output"], add_special_tokens=False)
    if not prefix or not answer or limit < 3:
        raise ValueError("Empty prompt/answer tokens or insufficient sequence length")
    # Reserve context, at least one answer token, and EOS, even for a long answer.
    answer = answer[: limit - 2] + [tokenizer.eos_token_id]
    prefix = prefix[-(limit - len(answer)) :]
    return prefix + answer, [-100] * len(prefix) + answer


def collate(examples, pad, device):
    width = max(len(x) for x, _ in examples)
    ids = torch.full((len(examples), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (seq, target) in enumerate(examples):
        ids[i, : len(seq)] = torch.tensor(seq)
        labels[i, : len(seq)] = torch.tensor(target)
        mask[i, : len(seq)] = 1
    return ids.to(device), mask.to(device), labels.to(device)


class Projection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.shape = (base.out_features, base.in_features)
        self.offset = None
        self.a = self.b = self.p = None
        self.qr_basis = None
        self.peer_a = self.peer_b = self.router = None
        self.local_weight = 1.0

    def forward(self, x):
        y = self.base(x)
        if self.offset is not None:
            y = y + F.linear(x, self.offset.to(x.dtype))
        if self.a is not None:
            h = F.dropout(x, self.dropout, training=self.training)
            output_factor = self.b if self.p is None else self.qr_basis @ self.p
            local = F.linear(F.linear(h, self.a.to(x.dtype)), output_factor.to(x.dtype))
            if self.peer_a is not None:
                peer = F.linear(F.linear(h, self.peer_a), self.peer_b)
                if self.router is None and self.training:
                    peer = peer.detach()  # FedDPA-T stops the shared branch in the private phase.
                weight = self.local_weight
                if self.router is not None:
                    logits = F.linear(x, self.router.to(x.dtype))
                    weight = logits.float().softmax(-1)[..., 1:].to(x.dtype)
                local = local * weight + peer * (1 - weight)
            y = y + self.scale * local
        return y


class Task:
    def __init__(self, cfg):
        self.progress = None
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        path = Path(cfg.model_path)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing local model at {path}. Download the authorized Base snapshot as described in README."
            )
        gpu = self.device.type == "cuda"
        if gpu:
            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA unavailable; use a GPU instance or --device cpu for a tiny fixture"
                )
            torch.cuda.set_device(self.device.index or 0)
        dtype = cfg.precision
        if dtype == "auto":
            dtype = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if gpu else "fp32"
        if dtype != "fp32" and not gpu:
            raise ValueError("Use fp32 on CPU")
        if dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 unsupported on this GPU; choose auto or fp16")
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs EOS")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        if config.model_type != "llama":
            raise ValueError("Expected a local Llama causal LM")
        if cfg.max_length > config.max_position_embeddings:
            raise ValueError("max_length exceeds model context")
        kwargs = {}
        if cfg.quantization != "none":
            if not gpu:
                raise ValueError("Quantization requires CUDA and bitsandbytes")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=cfg.quantization == "4bit",
                load_in_8bit=cfg.quantization == "8bit",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_quant_type="nf4",
            )
            kwargs["device_map"] = {"": torch.cuda.current_device()}
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=self.dtype, **kwargs
        )
        if not kwargs:
            self.model.to(self.device)
        self.model.requires_grad_(False)
        self.model.config.use_cache = False
        if cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.layers = {}
        for name, layer in list(self.model.named_modules()):
            if name.endswith((".q_proj", ".v_proj")):
                self.layers[name] = Projection(layer)
                self.model.set_submodule(name, self.layers[name])
        if len(self.layers) != 2 * config.num_hidden_layers:
            raise ValueError("Expected query and value projections in each decoder layer")

    def configure(self, factors, rank, seed, fixed_a=False, offset=None, *, qr_bases=None, inference=False):
        for n, (name, layer) in enumerate(self.layers.items()):
            layer.a = layer.b = layer.p = layer.router = None
            layer.qr_basis = None
            layer.peer_a = layer.peer_b = None
            layer.local_weight = 1.0
            layer.offset = None if offset is None else offset[name].to(self.device, self.dtype)
            if rank:
                a, b = initialize(layer.shape, rank, seed + n)
                layer.a = nn.Parameter(
                    factors.get(name + ".a", a).to(self.device).clone(), requires_grad=not fixed_a
                )
                if qr_bases is None:
                    layer.b = nn.Parameter(factors.get(name + ".b", b).to(self.device).clone())
                else:
                    p = factors.get(name + ".p", b).to(self.device)
                    if inference:
                        # Cache the effective factor across generated tokens for this evaluation.
                        layer.b = nn.Parameter(qr_bases[name] @ p, requires_grad=False)
                    else:
                        layer.qr_basis = qr_bases[name]
                        layer.p = nn.Parameter(p.clone())
                layer.scale = self.cfg.alpha / (rank if qr_bases is None else self.cfg.rank)
                layer.dropout = self.cfg.dropout

    def configure_pair(self, local, peer, seed, *, weight=None, routers=None):
        """The primary branch is trainable. Peer factors stay frozen on the device."""
        self.configure(local, self.cfg.rank, seed)
        for j, (name, layer) in enumerate(self.layers.items()):
            a, b = initialize(layer.shape, self.cfg.rank, self.cfg.seed + j)
            layer.peer_a = peer.get(name + ".a", a).to(self.device, self.dtype)
            layer.peer_b = peer.get(name + ".b", b).to(self.device, self.dtype)
            if routers is None:
                layer.local_weight = weight
            else:
                route = routers.get(name)
                if route is None:
                    rng = torch.Generator().manual_seed(seed + j)
                    bound = layer.shape[1] ** -0.5
                    route = torch.empty(2, layer.shape[1]).uniform_(-bound, bound, generator=rng)
                layer.router = nn.Parameter(route.to(self.device).clone())

    def factors(self, fixed_a=False, *, qr=False):
        return {
            name + "." + key: getattr(layer, key).detach().cpu().clone()
            for name, layer in self.layers.items()
            for key in (("b",) if fixed_a else ("a", "p" if qr else "b"))
        }

    def optimizer(self):
        return torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

    def loss_sum(self, examples):
        ids, mask, labels = collate(examples, self.tokenizer.pad_token_id, self.device)
        logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
        target = labels[:, 1:]
        keep = target != -100
        return F.cross_entropy(logits[keep].float(), target[keep], reduction="sum")

    @torch.no_grad()
    def validation(self, rows):
        if not rows:
            return None
        self.model.eval()
        losses = 0.0
        for i in range(0, len(rows), self.cfg.micro_batch):
            losses += self.loss_sum(rows[i : i + self.cfg.micro_batch]).item()
        return losses / sum(sum(v != -100 for v in y) for _, y in rows)

    def begin_progress(self, label, steps, start=0):
        self.progress = (label, steps, start, time.perf_counter())
        self.last_log = 0.

    def train(self, rows, steps, seed, *, optimizer=None, start=0, scaler=None):
        cfg = self.cfg
        self.tokenizer.padding_side = "right"
        self.model.train()
        torch.manual_seed(seed + start)
        opt = self.optimizer() if optimizer is None else optimizer
        if scaler is None:
            scaler = self.scaler()
        batch = cfg.micro_batch * cfg.accumulation
        per_epoch = math.ceil(len(rows) / batch)
        previous = None
        total_loss = tokens = 0
        for step in range(start, start + steps):
            epoch, group = divmod(step, per_epoch)
            if epoch != previous:
                g = torch.Generator().manual_seed(seed + epoch)
                order = torch.randperm(len(rows), generator=g).tolist()
                previous = epoch
            selected = [rows[j] for j in order[group * batch : (group + 1) * batch]]
            count = sum(sum(v != -100 for v in labels) for _, labels in selected)
            # A skipped FP16 step cannot count toward a compute-matched budget.
            # Retry the same examples and dropout sequence with a lower loss scale.
            for attempt in range(16):
                torch.manual_seed(seed + step)
                opt.zero_grad(set_to_none=True)
                group_loss = 0.0
                for i in range(0, len(selected), cfg.micro_batch):
                    loss = self.loss_sum(selected[i : i + cfg.micro_batch])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite LM loss")
                    scaler.scale(loss / count).backward()
                    group_loss += loss.detach().item()
                scaler.unscale_(opt)
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.clip_norm)
                if not torch.isfinite(norm) and not scaler.is_enabled():
                    raise FloatingPointError("Nonfinite LM gradient")
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= before:
                    total_loss += group_loss
                    break
            else:
                raise FloatingPointError(
                    "Persistent FP16 gradient overflow; use BF16 or reduce the batch"
                )
            tokens += count
            if self.progress:
                label, budget, first, began = self.progress
                done = step + 1 - first
                now = time.perf_counter()
                if done in (1, budget) or now - self.last_log >= 10:
                    elapsed = now - began
                    peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
                    print(f"{label} step={done}/{budget} loss={group_loss / count:.6f} "
                          f"elapsed_s={elapsed:.2f} eta_s={elapsed * (budget - done) / done:.2f} "
                          f"gpu_peak_bytes={peak}", flush=True)
                    self.last_log = now
        return total_loss / tokens, tokens

    def scaler(self):
        return torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16, init_scale=256)
