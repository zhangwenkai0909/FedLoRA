"""FedDPA-T with a private phase, shared phase and instance-wise inference."""

import random

import torch
import torch.nn.functional as F

from ..flan.data import prompt


def train(exp, i, shared, steps, seed):
    task = exp.task
    private_steps = steps // 2 if exp.round > 1 else 0
    weighted_loss = tokens = 0
    if private_steps:
        task.configure_pair(exp.private.get(i, {}), shared, exp.cfg.seed,
                            weight=exp.cfg.dpa_local_weight)
        loss, tokens = task.train(exp.train[i], private_steps, seed)
        weighted_loss = loss * tokens
        exp.private[i] = task.factors()
    task.configure(shared, exp.cfg.rank, exp.cfg.seed)
    loss, count = task.train(exp.train[i], steps - private_steps, seed, start=private_steps)
    return task.factors(), (weighted_loss + loss * count) / (tokens + count), tokens + count


@torch.inference_mode()
def instruction_features(task, rows):
    ids = [task.tokenizer.encode(prompt({"instruction": row["instruction"]}),
                                 add_special_tokens=True)[-task.cfg.max_length:] for row in rows]
    inputs = task.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(task.device)
    mask = inputs.attention_mask
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    hidden = task.model.model(**inputs, position_ids=positions, use_cache=False).last_hidden_state
    last = (mask * torch.arange(mask.shape[1], device=mask.device)).max(1).values
    return F.normalize(hidden[torch.arange(len(rows), device=mask.device), last].float(), dim=-1)


class InstanceMixer:
    """Select reference instructions using only this owner's training split."""

    def __init__(self, exp, owner):
        self.task = exp.task
        self.seed = exp.cfg.seed + owner
        self.count = exp.cfg.dpa_references
        self.maximum = exp.cfg.dpa_max_weight
        self.task.model.eval()
        self.set_weight(0.0)  # Paper section 4.3 uses the shared adapter for retrieval.
        rows = exp.train_rows[owner]
        size = exp.cfg.micro_batch
        self.features = torch.cat([instruction_features(self.task, rows[i:i + size])
                                   for i in range(0, len(rows), size)])

    def set_weight(self, weight):
        for layer in self.task.layers.values():
            layer.local_weight = weight

    def prepare(self, batch, client, begin):
        self.set_weight(0.0)  # Paper section 4.3 uses the shared adapter for retrieval.
        query = instruction_features(self.task, batch)
        available = len(self.features)
        indices = [random.Random(f"{self.seed}/{client}/{begin + j}").sample(
            range(available), min(self.count, available)) for j in range(len(batch))]
        references = self.features[torch.tensor(indices, device=query.device)]
        scores = (query[:, None] * references).sum(-1).mean(1)
        weights = (self.maximum * scores.clamp(0, 1)).to(self.task.dtype)
        self.set_weight(weights.repeat_interleave(self.task.cfg.beams)[:, None, None])
