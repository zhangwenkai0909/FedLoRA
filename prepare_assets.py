"""Download pinned public assets once. Training uses local files exclusively."""
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent / "assets"
MODEL = "roneneldan/TinyStories-1M"
MODEL_REV = "77f1b168e219585646439073245fe87e56b3023e"
DATASET = "cornell-movie-review-data/rotten_tomatoes"
DATA_REV = "aa13bc287fa6fcab6daf52f0dfb9994269ffea28"


def main():
    ROOT.mkdir(exist_ok=True)
    snapshot_download(MODEL, revision=MODEL_REV, local_dir=ROOT / "model",
                      allow_patterns=["*.json", "merges.txt", "pytorch_model.bin", "README.md"],
                      max_workers=2)
    manifest = {"model": MODEL, "model_revision": MODEL_REV, "dataset": DATASET,
                "dataset_revision": DATA_REV, "sampling_seed": 42, "splits": {}}
    for split, size in [("train", 128), ("test", 64)]:
        source = hf_hub_download(DATASET, f"{split}.parquet", revision=DATA_REV,
                                 repo_type="dataset")
        rows = pq.read_table(source, columns=["text", "label"]).to_pylist()
        rng = random.Random(42)
        chosen = []
        for label in (0, 1):
            chosen.extend(rng.sample([r for r in rows if r["label"] == label], size // 2))
        rng.shuffle(chosen)
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen).encode()
        path = ROOT / f"{split}.jsonl"
        path.write_bytes(data)
        manifest["splits"][split] = {"examples": size, "sha256": hashlib.sha256(data).hexdigest()}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(ROOT)


if __name__ == "__main__":
    main()
