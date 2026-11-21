"""Client-consistent visual partitions. All filesystem inputs are local."""

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset
from torchvision import datasets
from torchvision.datasets.folder import IMG_EXTENSIONS, default_loader


def domain_index(root, split):
    # Native DomainNet distributes images by domain and publishes separate file lists.
    lists = sorted(root.glob(f"*_{split}.txt")) or sorted(
        (root / "splits").glob(f"*_{split}.txt")
    )
    if lists:
        for manifest in lists:
            for line in manifest.read_text().splitlines():
                if line.strip():
                    relative, _ = line.rsplit(maxsplit=1)
                    domain, name, _ = Path(relative).parts
                    yield domain, name, root / relative
    else:
        folder = root / split
        for path in sorted(folder.glob("*/*/*")):
            if path.suffix.lower() in IMG_EXTENSIONS and path.is_file():
                domain, name, _ = path.relative_to(folder).parts
                yield domain, name, path


class DomainImages:
    def __init__(self, rows, classes, transform):
        indices = {name: i for i, name in enumerate(classes)}
        self.samples = [
            (p, indices[name]) for domain, name, p in rows if name in indices
        ]
        self.groups = [domain for domain, name, p in rows if name in indices]
        self.transform = transform
        self.targets = [label for _, label in self.samples]

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(default_loader(path)), label

    def __len__(self):
        return len(self.samples)


@dataclass
class VisionData:
    train: object
    test: object
    partitions: list
    seen: list
    unseen: list
    classes: list
    domains: list


def partition_indices(labels, groups, client_groups, priors, rng):
    labels, groups = np.asarray(labels), np.asarray(groups)
    parts = [[] for _ in priors]
    for group in sorted(set(groups)):
        clients = np.flatnonzero(np.asarray(client_groups) == group)
        for label in np.unique(labels[groups == group]):
            ids = rng.permutation(np.flatnonzero((labels == label) & (groups == group)))
            mass = priors[clients, label]
            if mass.sum() == 0:
                raise ValueError(f"No client assigned to class {label} in {group}")
            ends = np.rint(np.cumsum(mass / mass.sum()) * len(ids)).astype(int)
            for client, block in zip(clients, np.split(ids, ends[:-1]), strict=True):
                parts[client].extend(block.tolist())
    return parts


def load_data(cfg, transform):
    rng = np.random.default_rng(cfg.split_seed)
    n = cfg.clients
    root = Path(cfg.data_dir)
    if cfg.smoke:
        classes = list(map(str, range(6)))

        def fake(copies):
            targets = torch.arange(len(classes)).repeat(copies)
            images = torch.randn(
                len(targets), 3, 16, 16, generator=torch.Generator().manual_seed(copies)
            )
            return TensorDataset(images, targets), targets.numpy()

        train, y = fake(48)
        test, z = fake(24)
        coarse = np.repeat(np.arange(3), 2)
    elif cfg.dataset == "cifar100":
        train = datasets.CIFAR100(root, train=True, transform=transform, download=False)
        test = datasets.CIFAR100(root, train=False, transform=transform, download=False)
        classes, y, z = train.classes, train.targets, test.targets
        with (root / train.base_folder / "train").open("rb") as f:
            raw = pickle.load(f, encoding="latin1")
        coarse = np.zeros(len(classes), dtype=int)
        coarse[raw["fine_labels"]] = raw["coarse_labels"]
    else:
        if cfg.partition != "gl":
            raise ValueError(
                "DomainNet uses domain-specific Dirichlet partitions (--partition gl)"
            )
        rows = list(domain_index(root, "train"))
        domains = sorted({domain for domain, _, _ in rows})
        if len(domains) != 6 or n < 6:
            raise ValueError(
                "Expected six DomainNet domains with official train lists or train/<domain>/<class>/ images, and >=6 clients"
            )
        counts = Counter(name for _, name, _ in rows)
        classes = sorted(sorted(counts, key=lambda k: (-counts[k], k))[:10])
        if len(classes) != 10:
            raise ValueError("Expected at least ten classes in DomainNet training data")
        train = DomainImages(rows, classes, transform)
        test = DomainImages(list(domain_index(root, "test")), classes, transform)
        if set(test.groups) != set(domains):
            raise ValueError("Expected test examples from all six domains")
        y, z = train.targets, test.targets

    k = len(classes)
    priors = rng.dirichlet(np.full(k, cfg.concentration), n)
    if cfg.partition == "sc":
        supers = np.unique(coarse)
        if len(supers) > n:
            raise ValueError(
                "SC needs at least one client per superclass (20 for CIFAR-100)"
            )
        for i, sc in enumerate(rng.permutation(np.resize(supers, n))):
            priors[i, coarse != sc] = 0
        priors /= priors.sum(axis=1, keepdims=True)
    elif cfg.partition == "patho":
        per_client = min(10, k)
        if per_client * n < k:
            raise ValueError("Increase the client count to cover all fine classes")
        order = rng.permutation(k)
        priors.fill(0)
        for i in range(n):
            priors[i, order[(np.arange(per_client) + per_client * i) % k]] = 1
        # Overlapping, varied client supports while keeping all class counts fixed.
        for _ in range(n * per_client * 8):
            i, j = rng.choice(n, 2, replace=False)
            left = np.flatnonzero((priors[i] > 0) & (priors[j] == 0))
            right = np.flatnonzero((priors[j] > 0) & (priors[i] == 0))
            if len(left) and len(right):
                a, b = rng.choice(left), rng.choice(right)
                priors[i, [a, b]], priors[j, [a, b]] = [0, 1], [1, 0]
    domains = getattr(train, "groups", None)
    if domains is None:
        train_groups, test_groups, client_groups = (
            ["all"] * len(y),
            ["all"] * len(z),
            ["all"] * n,
        )
    else:
        train_groups, test_groups = domains, test.groups
        client_groups = np.resize(sorted(set(domains)), n).tolist()
    tr = partition_indices(y, train_groups, client_groups, priors, rng)
    te = partition_indices(z, test_groups, client_groups, priors, rng)
    parts = []
    for i, (support, query) in enumerate(zip(tr, te, strict=True)):
        support = rng.permutation(support).tolist()
        nval = max(1, round(0.1 * len(support)))
        if nval >= len(support) or not query:
            raise ValueError(
                f"Empty client split for {i}. Change seed, concentration or client count."
            )
        query = rng.permutation(query).tolist()
        parts.append(
            {
                "train": support[nval:][: cfg.train_cap or None],
                "val": support[:nval],
                "test": query[: cfg.test_cap or None],
            }
        )
    order = np.random.default_rng(cfg.split_seed).permutation(n)
    held = max(1, round(0.2 * n))
    return VisionData(
        train,
        test,
        parts,
        sorted(order[held:].tolist()),
        sorted(order[:held].tolist()),
        list(classes),
        client_groups,
    )
