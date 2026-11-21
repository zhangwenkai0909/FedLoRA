"""One device-resident ViT reused sequentially by isolated logical clients."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from transformers import ViTConfig, ViTImageProcessor, ViTModel

from .aggregation import initialize


class Projection(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.empty(base.out_features, rank))
        self.router = nn.Parameter(
            torch.zeros(2, base.in_features), requires_grad=False
        )
        self.mix = False
        self.parents = []
        self.offset = None

    def forward(self, x):
        local = F.linear(F.linear(x, self.a), self.b)
        if self.mix:
            a, b = self.parents[0]
            weights = F.softmax(F.linear(x, self.router), dim=-1)
            return (
                self.base(x)
                + weights[..., :1] * local
                + weights[..., 1:] * F.linear(F.linear(x, a), b)
            )
        value = self.base(x) + local
        if self.offset is not None:
            value = value + F.linear(x, self.offset)
        for a, b in self.parents:
            value = value + F.linear(F.linear(x, a), b)
        return value


def image_transform(cfg):
    if cfg.smoke:
        return None
    p = ViTImageProcessor.from_pretrained(cfg.model_dir, local_files_only=True)
    size = (p.size["height"], p.size["width"])
    return transforms.Compose(
        [
            transforms.Resize(
                size, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            transforms.Normalize(p.image_mean, p.image_std),
        ]
    )


class VisionTask(nn.Module):
    def __init__(self, cfg, data):
        super().__init__()
        self.cfg, self.data = cfg, data
        if cfg.smoke:
            config = ViTConfig(
                image_size=16,
                patch_size=4,
                hidden_size=24,
                num_hidden_layers=1,
                num_attention_heads=3,
                intermediate_size=48,
            )
            vit = ViTModel(config, add_pooling_layer=False)
        else:
            vit = ViTModel.from_pretrained(
                cfg.model_dir, local_files_only=True, add_pooling_layer=False
            )
        self.vit = vit.requires_grad_(False)
        self.head = nn.Linear(vit.config.hidden_size, len(data.classes))
        self.layers = {}
        for name, layer in list(vit.named_modules()):
            if name.endswith((".query", ".value")) and isinstance(layer, nn.Linear):
                proj = Projection(layer, cfg.rank)
                vit.set_submodule(name, proj)
                self.layers[name] = proj
        if len(self.layers) != vit.config.num_hidden_layers * 2:
            raise ValueError(
                "Expected separate ViT query and value projections in every layer"
            )
        self.to(cfg.device)
        self.initial_head = self.head_state()

    def head_state(self):
        return {
            "head." + k: v.detach().cpu().clone()
            for k, v in self.head.state_dict().items()
        }

    def fresh(self, seed):
        state = {}
        for i, (name, proj) in enumerate(self.layers.items()):
            a, b = initialize(proj.base.weight.shape, self.cfg.rank, seed + i)
            state[name + ".a"], state[name + ".b"] = a, b
        return state

    @torch.no_grad()
    def configure(
        self, active, head, parents, offset, freeze_a, freeze_head, mix=False
    ):
        device = self.cfg.device
        self.head.load_state_dict({k: head["head." + k] for k in ("weight", "bias")})
        self.head.requires_grad_(not freeze_head)
        for n, p in self.layers.items():
            p.mix = mix
            p.router.requires_grad_(mix)
            if mix:
                if n + ".router" in active:
                    p.router.copy_(active[n + ".router"])
                else:
                    p.router.zero_()
            p.a.copy_(active[n + ".a"])
            p.b.copy_(active[n + ".b"])
            p.a.requires_grad_(not freeze_a)
            p.parents = [
                (s[n + ".a"].to(device), s[n + ".b"].to(device)) for s in parents
            ]
            p.offset = None if not offset else offset[n].to(device)

    def loader(self, client, split, seed):
        ds = self.data.test if split == "test" else self.data.train
        idx = self.data.partitions[client][split]
        return DataLoader(
            Subset(ds, idx),
            batch_size=self.cfg.batch,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(seed),
            num_workers=self.cfg.workers,
        )

    def forward(self, x):
        return self.head(self.vit(pixel_values=x).last_hidden_state[:, 0])

    def fit(self, client, epochs, seed, penalty=0.0, steps=0):
        self.train()
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad),
            lr=self.cfg.lr,
            weight_decay=0.01,
        )
        loader = self.loader(client, "train", seed)
        completed = 0
        accumulation = self.cfg.accumulation
        updates_per_epoch = (len(loader) + accumulation - 1) // accumulation
        epochs = (
            epochs
            if not steps
            else (steps + updates_per_epoch - 1) // updates_per_epoch
        )
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            group_samples = 0
            for index, (x, y) in enumerate(loader):
                logits = self(x.to(self.cfg.device))
                loss = F.cross_entropy(logits, y.to(self.cfg.device))
                if penalty:
                    for p in self.layers.values():
                        for _, b in p.parents:
                            loss = loss + penalty * (b.T @ p.b).square().sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite client loss")
                (loss * len(y)).backward()
                group_samples += len(y)
                if (index + 1) % accumulation and index + 1 != len(loader):
                    continue
                for group in opt.param_groups:
                    for param in group["params"]:
                        if param.grad is not None:
                            param.grad.div_(group_samples)
                opt.step()
                opt.zero_grad(set_to_none=True)
                group_samples = 0
                completed += 1
                if steps and completed == steps:
                    break
        adapters = {
            n + "." + k: getattr(p, k).detach().cpu().clone()
            for n, p in self.layers.items()
            for k in ("a", "b")
        }
        return adapters, self.head_state()

    @torch.no_grad()
    def accuracy(self, client, split):
        self.eval()
        correct = total = 0
        for x, y in self.loader(client, split, 0):
            logit = self(x.to(self.cfg.device))
            correct += (logit.argmax(1).cpu() == y).sum().item()
            total += len(y)
        return correct / total
