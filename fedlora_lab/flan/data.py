"""Convert the pinned FedDPA split without moving examples between tasks."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "cf638c11ecf931b2a3be841d3062912b855f3a8d"
TASKS = {
    "dataset1": (
        "glue_qqp",
        "snli",
        "web_nlg_en",
        "fix_punct",
        "cola",
        "wic",
        "definite_pronoun_resolution",
        "trec",
    ),
    "dataset2": (
        "paws_wiki",
        "hellaswag",
        "qnli",
        "word_segment",
        "gigaword",
        "bool_q",
        "sentiment140",
        "arc_easy",
    ),
}
SOURCE_HASH = {
    "dataset1": "467a71391cde38ebe7c58c85c0d09656322378a2103f63620095431d0a29bcc7",
    "dataset2": "1ca32c452f07968448ae5855844bdf350f580034f982c5d8088502150dcb5cde",
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def prompt(row):
    text = "### Instruction:\n" + row["instruction"]
    if row.get("input"):
        text += "\n\n### Input:\n" + row["input"]
    return text + "\n\n### Response:\n"


def validate(folder, dataset):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["dataset"], manifest["source_sha256"]) != (dataset, SOURCE_HASH[dataset]):
        raise ValueError("Wrong dataset or source revision")
    seen = set()
    clients = []
    for client, task in enumerate(TASKS[dataset]):
        splits = {}
        for split, expected in (("train", 300), ("test", 200)):
            file = f"{client}/{split}.jsonl"
            raw = (folder / file).read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            if digest(raw) != manifest["files"][file] or len(rows) != expected:
                raise ValueError(f"Checksum or count mismatch: {file}")
            for row in rows:
                key = " ".join(prompt(row).casefold().split())
                if (
                    row["task"] != task
                    or key in seen
                    or not row["instruction"].strip()
                    or not row["output"].strip()
                ):
                    raise ValueError(
                        f"Wrong task, duplicate prompt, leakage or empty field: {file}"
                    )
                seen.add(key)
            splits[split] = rows
        clients.append(splits)
    return clients


def prepare(root, dataset, source):
    folder = root / dataset
    if folder.exists():
        validate(folder, dataset)
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch) / dataset
        stage.mkdir()
        files, origins = {}, {}
        source_hash = hashlib.sha256()

        def read(file):
            relative = f"data/{dataset}/{file}"
            if source:
                raw = (source / relative).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/Lydia-yang/FedDPA/{REVISION}/{relative}"
                with urlopen(url, timeout=60) as response:
                    raw = response.read()
            source_hash.update(raw)
            return raw

        def write(client, split, rows):
            file = f"{client}/{split}.jsonl"
            path = stage / file
            path.parent.mkdir(exist_ok=True)
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            path.write_bytes(raw)
            files[file] = digest(raw)

        for index in range(8):
            file = f"8/local_training_{index}.json"
            rows = json.loads(read(file))
            (task,) = {r["task"] for r in rows}
            client = TASKS[dataset].index(task)
            origins[client] = dict(task=task, client_id=client, train_file=file, train=len(rows))
            write(client, "train", rows)
        test_file = "flan_test_200_selected_nstrict_1.jsonl"
        tests = [json.loads(line) for line in read(test_file).splitlines()]
        for client, task in enumerate(TASKS[dataset]):
            rows = [r for r in tests if r["task"] == task]
            origins[client].update(test_file=test_file, test=len(rows))
            write(client, "test", rows)
        manifest = dict(
            dataset=dataset,
            revision=REVISION,
            source_sha256=source_hash.hexdigest(),
            clients=[origins[i] for i in range(8)],
            files=files,
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        validate(stage, dataset)
        stage.rename(folder)


def select_splits(clients, cfg):
    result = []
    for i, splits in enumerate(clients[: cfg.clients]):
        train = splits["train"][: cfg.train_cap]
        count = round(len(train) * cfg.validation_ratio)
        if cfg.validation_ratio and not 0 < count < len(train):
            raise ValueError("Validation ratio leaves an empty train or validation split")
        val = set(random.Random(cfg.seed + i).sample(range(len(train)), count))
        result.append(
            {
                "train": [r for j, r in enumerate(train) if j not in val],
                "validation": [r for j, r in enumerate(train) if j in val],
                "test": splits["test"][: cfg.test_cap],
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "validate"])
    p.add_argument("--dataset", choices=TASKS, default="dataset1")
    p.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/data/flan"))
    p.add_argument("--source", type=Path, help="Optional local FedDPA checkout")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.dataset, args.source)
    clients = validate(args.root / args.dataset, args.dataset)
    print([(r["train"][0]["task"], len(r["train"]), len(r["test"])) for r in clients])


if __name__ == "__main__":
    main()
